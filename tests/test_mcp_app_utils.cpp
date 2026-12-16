/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/include/app/mcp_app_utils.hpp"
#include "core/camera.hpp"
#include "core/error.hpp"
#include "core/scene.hpp"
#include "mcp/mcp_tools.hpp"
#include "visualizer/scene_capture_job_queue.hpp"
#include "visualizer/visualizer.hpp"

#include <chrono>
#include <condition_variable>
#include <cuda_runtime_api.h>
#include <deque>
#include <filesystem>
#include <future>
#include <gtest/gtest.h>
#include <mutex>
#include <thread>

namespace {

    TEST(McpSelectionMaskComparison, CountsGroupChangesAndUsesCachedCountsForSingleMasks) {
        using lfs::app::changed_selection_count;
        using lfs::app::SelectionMaskComparison;
        using lfs::core::Device;
        using lfs::core::Tensor;

        const auto before = std::make_shared<Tensor>(
            Tensor::from_vector({1, 0, 3}, {3}, Device::CPU).to(lfs::core::DataType::UInt8));
        const auto after = std::make_shared<Tensor>(
            Tensor::from_vector({2, 0, 3}, {3}, Device::CPU).to(lfs::core::DataType::UInt8));
        EXPECT_EQ(changed_selection_count(before, after, SelectionMaskComparison::Host, 2, 2), 1);
        EXPECT_EQ(changed_selection_count(before, after, SelectionMaskComparison::Native), 1);
        EXPECT_EQ(changed_selection_count(before, before, SelectionMaskComparison::Host, 2, 2), 0);
        EXPECT_EQ(changed_selection_count({}, after, SelectionMaskComparison::Host, 0, 2), 2);
        EXPECT_EQ(changed_selection_count(before, {}, SelectionMaskComparison::Host, 2, 0), 2);
    }

    TEST(McpSelectionMaskComparison, HostComparisonCountsChangesInCudaGroupMasks) {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            GTEST_SKIP() << "CUDA device unavailable";
        }

        using lfs::app::changed_selection_count;
        using lfs::app::SelectionMaskComparison;
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        const auto before = std::make_shared<Tensor>(
            Tensor::from_vector({1, 0, 3, 0}, {4}, Device::CPU).to(DataType::UInt8).to(Device::CUDA));
        const auto after = std::make_shared<Tensor>(
            Tensor::from_vector({2, 0, 3, 0}, {4}, Device::CPU).to(DataType::UInt8).to(Device::CUDA));
        EXPECT_EQ(changed_selection_count(before, after, SelectionMaskComparison::Host, 2, 2), 1);
    }

    class ScopedToolRegistration {
    public:
        explicit ScopedToolRegistration(std::string name) : name_(std::move(name)) {}
        ~ScopedToolRegistration() {
            lfs::mcp::ToolRegistry::instance().unregister_tool(name_);
        }

    private:
        std::string name_;
    };

    class FakeVisualizer final : public lfs::vis::Visualizer {
    public:
        FakeVisualizer() : viewer_thread_id_(std::this_thread::get_id()) {}

        void run() override {}
        void setParameters(const lfs::core::param::TrainingParameters&) override {}
        std::expected<void, std::string> loadPLY(const std::filesystem::path&) override {
            return std::unexpected("not implemented");
        }
        std::expected<void, std::string> addSplatFile(const std::filesystem::path&) override {
            return std::unexpected("not implemented");
        }
        std::expected<void, std::string> loadDataset(const std::filesystem::path&) override {
            return std::unexpected("not implemented");
        }
        std::expected<void, std::string> loadCheckpointForTraining(const std::filesystem::path&) override {
            return std::unexpected("not implemented");
        }
        void consolidateModels() override {}
        std::expected<void, std::string> clearScene() override { return {}; }
        lfs::core::Scene& getScene() override { return scene_; }
        lfs::vis::SceneManager* getSceneManager() override { return nullptr; }
        lfs::vis::RenderingManager* getRenderingManager() override { return nullptr; }

        bool postWork(WorkItem work) override {
            {
                std::lock_guard lock(mutex_);
                if (!accept_work_) {
                    return false;
                }
                ++post_count_;
                work_queue_.push_back(std::move(work));
            }
            cv_.notify_all();
            return true;
        }

        [[nodiscard]] bool isOnViewerThread() const override {
            return std::this_thread::get_id() == viewer_thread_id_;
        }
        [[nodiscard]] bool acceptsPostedWork() const override {
            std::lock_guard lock(mutex_);
            return accept_work_;
        }

        void setShutdownRequestedCallback(std::function<void()>) override {}
        std::expected<void, std::string> startTraining() override {
            return std::unexpected("not implemented");
        }
        lfs::Result<void> projectSave(bool) override {
            return {};
        }
        lfs::Result<void> projectSaveAs(
            const std::filesystem::path&, bool) override {
            return {};
        }
        lfs::Result<void> projectCreateAt(
            const std::filesystem::path&,
            lfs::vis::ProjectSwitchDisposition,
            bool = false) override {
            return {};
        }
        lfs::Result<lfs::vis::ProjectOpenOutcome> projectOpen(
            const std::filesystem::path&,
            lfs::vis::ProjectSwitchDisposition) override {
            return lfs::vis::ProjectOpenOutcome::Opened;
        }
        lfs::Result<void> projectCompact() override {
            return {};
        }
        lfs::Result<bool> projectIsDirty() override {
            return false;
        }
        lfs::Result<bool> projectHasPath() override {
            return false;
        }
        lfs::Result<lfs::vis::ProjectInfo>
        projectGetInfo() override {
            ++info_calls_;
            lfs::vis::ProjectInfo info;
            info.path = path_;
            info.generation = published_generation_;
            info.project_write_running = false;
            return info;
        }
        lfs::Result<std::optional<lfs::io::project::ProjectLicense>>
        projectGetLicense() override {
            return std::optional<lfs::io::project::ProjectLicense>{};
        }
        lfs::Result<void> projectSetLicense(
            const lfs::io::project::ProjectLicense&) override {
            return {};
        }
        lfs::Result<void> projectClearLicense() override { return {}; }

        lfs::Result<lfs::vis::ProjectWritePoll>
        projectPollWrite() override {
            ++poll_calls_;
            lfs::vis::ProjectWritePoll poll;
            poll.running = remaining_running_ > 0;
            if (remaining_running_ > 0) {
                --remaining_running_;
            }
            poll.generation = poll.running
                                  ? previous_generation_
                                  : published_generation_;
            poll.path = path_;
            return poll;
        }

        void setWaitState(
            std::filesystem::path path,
            const std::uint64_t previous_generation,
            const std::uint64_t published_generation,
            const int remaining_running) {
            path_ = std::move(path);
            previous_generation_ = previous_generation;
            published_generation_ = published_generation;
            remaining_running_ = remaining_running;
            info_calls_ = 0;
            poll_calls_ = 0;
        }

        [[nodiscard]] int infoCalls() const {
            return info_calls_;
        }
        [[nodiscard]] int pollCalls() const {
            return poll_calls_;
        }

        [[nodiscard]] int postCount() const {
            std::lock_guard lock(mutex_);
            return post_count_;
        }

        bool waitForPostedWork(const std::chrono::milliseconds timeout = std::chrono::seconds(1)) {
            std::unique_lock lock(mutex_);
            return cv_.wait_for(lock, timeout, [this] { return !work_queue_.empty(); });
        }

        bool runNextWorkItem() {
            WorkItem item;
            {
                std::lock_guard lock(mutex_);
                if (work_queue_.empty()) {
                    return false;
                }
                item = std::move(work_queue_.front());
                work_queue_.pop_front();
            }

            if (item.run) {
                item.run();
            }
            return true;
        }

        void setAcceptWork(const bool accept_work) {
            std::lock_guard lock(mutex_);
            accept_work_ = accept_work;
        }

    private:
        lfs::core::Scene scene_;
        std::thread::id viewer_thread_id_;
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        std::deque<WorkItem> work_queue_;
        int post_count_ = 0;
        bool accept_work_ = true;
        std::filesystem::path path_;
        std::uint64_t previous_generation_ = 0;
        std::uint64_t published_generation_ = 0;
        int remaining_running_ = 0;
        int info_calls_ = 0;
        int poll_calls_ = 0;
    };

} // namespace

TEST(SceneCaptureJobQueueTest, MeshAddedBeforeRequestUsesNextFramesMeshState) {
    lfs::vis::SceneCaptureJobQueue jobs;
    int completed = 0;
    int canceled = 0;
    bool scene_has_mesh = false;
    ASSERT_TRUE(jobs.post({.run = [&] { ++completed; }, .cancel = [&] { ++canceled; }}));
    scene_has_mesh = true; // mutation after posting, before the next frame
    ASSERT_TRUE(jobs.beginFrame(scene_has_mesh));
    EXPECT_TRUE(jobs.needsSceneReadback());
    jobs.completeFrame();
    EXPECT_EQ(completed, 1);
    EXPECT_EQ(canceled, 0);
}

TEST(SceneCaptureJobQueueTest, ViewerThreadRenderWorkWaitsForNextCaptureGate) {
    lfs::vis::SceneCaptureJobQueue jobs;
    int completed = 0;
    EXPECT_FALSE(jobs.beginFrame(true));
    EXPECT_FALSE(jobs.needsSceneReadback()); // current frame's gate
    ASSERT_TRUE(jobs.post({.run = [&] { ++completed; }, .cancel = [] {}}));
    jobs.completeFrame(); // current frame's render work
    EXPECT_EQ(completed, 0);
    ASSERT_TRUE(jobs.beginFrame(true));
    EXPECT_TRUE(jobs.needsSceneReadback());
    jobs.completeFrame();
    EXPECT_EQ(completed, 1);
}

TEST(SceneCaptureJobQueueTest, SceneSwitchCancelsPendingAndActiveJobsExactlyOnce) {
    lfs::vis::SceneCaptureJobQueue jobs;
    int completed = 0;
    int canceled = 0;
    const auto post = [&] {
        return jobs.post({.run = [&] { ++completed; }, .cancel = [&] { ++canceled; }});
    };
    ASSERT_TRUE(post());
    ASSERT_TRUE(jobs.beginFrame(true));
    ASSERT_TRUE(post());
    jobs.cancelAll(); // scene replacement before the capture gate
    jobs.cancelAll(); // scene cleared event may follow
    EXPECT_FALSE(jobs.needsSceneReadback());
    EXPECT_FALSE(jobs.beginFrame(true));
    jobs.completeFrame();
    EXPECT_EQ(completed, 0);
    EXPECT_EQ(canceled, 2);
}

TEST(SceneCaptureJobQueueTest, IdleRequestDemandsAFrameWithoutAnotherSceneEvent) {
    lfs::vis::SceneCaptureJobQueue jobs;
    int completed = 0;
    EXPECT_FALSE(jobs.hasPending());
    EXPECT_FALSE(jobs.hasWork());
    ASSERT_TRUE(jobs.post({.run = [&] { ++completed; }, .cancel = [] {}}));
    EXPECT_TRUE(jobs.hasPending());
    EXPECT_TRUE(jobs.hasWork());
    ASSERT_TRUE(jobs.beginFrame(false));
    EXPECT_FALSE(jobs.hasPending());
    EXPECT_FALSE(jobs.needsSceneReadback());
    jobs.completeFrame();
    EXPECT_EQ(completed, 1);
    EXPECT_FALSE(jobs.hasWork());
}

TEST(McpAppUtilsTest, PostAndWaitExecutesInlineOnViewerThread) {
    FakeVisualizer viewer;
    bool ran = false;

    const auto result = lfs::app::post_and_wait(&viewer, [&]() {
        ran = true;
        return nlohmann::json{{"success", true}, {"mode", "inline"}};
    });

    EXPECT_TRUE(ran);
    EXPECT_EQ(viewer.postCount(), 0);
    EXPECT_TRUE(result["success"].get<bool>());
    EXPECT_EQ(result["mode"], "inline");
}

TEST(McpAppUtilsTest, PostAndWaitBlocksNativeDialogsOnlyForTheGuiWork) {
    FakeVisualizer viewer;
    EXPECT_FALSE(lfs::vis::gui::nativeFileDialogsBlocked());
    const auto blocked = lfs::app::post_and_wait(&viewer, [] {
        EXPECT_TRUE(lfs::vis::gui::nativeFileDialogsBlocked());
        EXPECT_TRUE(lfs::vis::gui::OpenFileDialog().empty());
        return nlohmann::json{{"success", true}};
    });
    EXPECT_EQ(blocked["error"],
              "This MCP operation requested a native file dialog. Use project_save_as, project_open, scene.load_ply, or scene.load_dataset with an explicit path instead.");
    EXPECT_FALSE(lfs::vis::gui::nativeFileDialogsBlocked());
}

TEST(McpAppUtilsTest, PostAndWaitQueuesAndWaitsOffViewerThread) {
    FakeVisualizer viewer;
    std::promise<nlohmann::json> result_promise;
    auto result_future = result_promise.get_future();

    std::jthread worker([&](std::stop_token) {
        try {
            result_promise.set_value(lfs::app::post_and_wait(&viewer, []() {
                return nlohmann::json{{"success", true}, {"mode", "queued"}};
            }));
        } catch (...) {
            result_promise.set_exception(std::current_exception());
        }
    });

    ASSERT_TRUE(viewer.waitForPostedWork());
    ASSERT_EQ(viewer.postCount(), 1);
    ASSERT_TRUE(viewer.runNextWorkItem());

    const auto result = result_future.get();
    EXPECT_TRUE(result["success"].get<bool>());
    EXPECT_EQ(result["mode"], "queued");
}

TEST(McpAppUtilsTest, PostAndWaitReturnsQueuedExceptionWithoutUnwindingWorkQueue) {
    FakeVisualizer viewer;
    std::promise<void> result_promise;
    auto result_future = result_promise.get_future();

    std::jthread worker([&](std::stop_token) {
        try {
            (void)lfs::app::post_and_wait(&viewer, []() -> nlohmann::json {
                throw std::runtime_error("posted work failed");
            });
            result_promise.set_value();
        } catch (...) {
            result_promise.set_exception(std::current_exception());
        }
    });

    ASSERT_TRUE(viewer.waitForPostedWork());
    EXPECT_NO_THROW(EXPECT_TRUE(viewer.runNextWorkItem()));
    EXPECT_THROW(result_future.get(), std::runtime_error);
}

TEST(McpAppUtilsTest, ToolRegistryHandlerUsingPostAndWaitExecutesInlineOnViewerThread) {
    static constexpr const char* kToolName = "test.mcp.viewer_thread.inline";
    ScopedToolRegistration cleanup(kToolName);
    FakeVisualizer viewer;
    bool handler_ran = false;

    lfs::mcp::ToolRegistry::instance().register_tool(
        lfs::mcp::McpTool{
            .name = kToolName,
            .description = "Viewer-thread inline execution regression test",
            .input_schema = {.type = "object", .properties = nlohmann::json::object(), .required = {}},
            .metadata = {.category = "test", .kind = "command", .runtime = "gui", .thread_affinity = "gui_thread"}},
        [&viewer, &handler_ran](const nlohmann::json&) -> nlohmann::json {
            return lfs::app::post_and_wait(&viewer, [&handler_ran]() {
                handler_ran = true;
                return nlohmann::json{{"success", true}, {"mode", "inline_tool"}};
            });
        });

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(kToolName, nlohmann::json::object());

    EXPECT_TRUE(handler_ran);
    EXPECT_EQ(viewer.postCount(), 0);
    EXPECT_TRUE(result["success"].get<bool>());
    EXPECT_EQ(result["mode"], "inline_tool");
}

TEST(McpAppUtilsTest, PostAndWaitReturnsShutdownErrorOnViewerThreadWhenWorkRejected) {
    FakeVisualizer viewer;
    viewer.setAcceptWork(false);

    const auto result = lfs::app::post_and_wait(&viewer, []() -> std::expected<void, std::string> {
        return {};
    });

    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error(), "Viewer is shutting down");
}

TEST(McpAppUtilsTest, WaitForProjectGenerationPollsUntilTerminalThenInfosOnce) {
    FakeVisualizer viewer;
    const std::filesystem::path path{"/tmp/wait-generation.licht"};
    viewer.setWaitState(path, 4, 5, 3);

    const auto info = lfs::app::wait_for_project_generation(
        &viewer, 4, path, true);

    ASSERT_TRUE(info) << lfs::format_for_developer(info.error());
    EXPECT_EQ(info->generation, 5u);
    ASSERT_TRUE(info->path.has_value());
    EXPECT_EQ(*info->path, path);
    EXPECT_EQ(viewer.infoCalls(), 1);
    EXPECT_GE(viewer.pollCalls(), 4);
}

TEST(McpAppUtilsTest, WaitForProjectWritePollsUntilTerminalThenInfosOnce) {
    FakeVisualizer viewer;
    const std::filesystem::path path{"/tmp/wait-write.licht"};
    viewer.setWaitState(path, 2, 2, 2);

    const auto info = lfs::app::wait_for_project_write(
        &viewer, "Project compaction");

    ASSERT_TRUE(info) << lfs::format_for_developer(info.error());
    EXPECT_EQ(info->generation, 2u);
    EXPECT_EQ(viewer.infoCalls(), 1);
    EXPECT_GE(viewer.pollCalls(), 3);
}

TEST(SceneNodeCountsTest, ReopenedCameraGroupReportsCameraChildren) {
    // Project restore writes camera-group gaussian_count as 0. The scene tree
    // counts camera children, and that is the count MCP must report.
    const auto make_camera = []() {
        return std::make_shared<lfs::core::Camera>(
            lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
            lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
            100.0f, 100.0f, 32.0f, 32.0f,
            lfs::core::Tensor(), lfs::core::Tensor(), lfs::core::CameraModelType::PINHOLE,
            "frame.png", std::filesystem::path{}, std::filesystem::path{}, 64, 64, 0);
    };

    lfs::core::Scene scene;
    const auto group_id = scene.addCameraGroup("Training", lfs::core::NULL_NODE, 0);
    ASSERT_NE(group_id, lfs::core::NULL_NODE);
    for (int i = 0; i < 3; ++i) {
        ASSERT_NE(scene.addCamera("frame" + std::to_string(i) + ".png", group_id, make_camera()),
                  lfs::core::NULL_NODE);
    }

    const auto* group = scene.getNodeById(group_id);
    ASSERT_NE(group, nullptr);
    EXPECT_EQ(group->gaussian_count.load(std::memory_order_acquire), 0u);
    EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*group), 3u);
    EXPECT_EQ(group->gaussian_count.load(std::memory_order_acquire), 0u);

    const auto plain = scene.addGroup("notes");
    ASSERT_NE(plain, lfs::core::NULL_NODE);
    const auto* plain_node = scene.getNodeById(plain);
    ASSERT_NE(plain_node, nullptr);
    EXPECT_EQ(lfs::app::SceneNodeCounts(scene).get(*plain_node), 0u);
}
