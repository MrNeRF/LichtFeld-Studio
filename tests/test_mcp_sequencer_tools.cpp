/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "user_shader_test_access.hpp"

#include "app/include/app/mcp_sequencer_tools.hpp"
#include "core/scene.hpp"
#include "mcp/mcp_tools.hpp"
#include "python/python_runtime.hpp"
#include "sequencer/animation_clip.hpp"
#include "sequencer/keyframe.hpp"
#include "visualizer/ipc/view_context.hpp"
#include "visualizer/sequencer/sequencer_controller.hpp"
#include "visualizer/visualizer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <future>
#include <gtest/gtest.h>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

    using json = nlohmann::json;

    constexpr std::array<const char*, 18> kSequencerToolNames = {
        "sequencer.get",
        "sequencer.reveal_get",
        "sequencer.reveal_set",
        "sequencer.reveal_remove",
        "sequencer.add_keyframe",
        "sequencer.update_keyframe",
        "sequencer.select_keyframe",
        "sequencer.go_to_keyframe",
        "sequencer.delete_keyframe",
        "sequencer.set_easing",
        "sequencer.play_pause",
        "sequencer.clear",
        "sequencer.save_path",
        "sequencer.load_path",
        "sequencer.set_playback_speed",
        "sequencer.load_ply_sequence",
        "sequencer.set_ply_source_playback",
        "sequencer.scrub",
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
                work_queue_.push_back(std::move(work));
            }
            cv_.notify_all();
            return true;
        }

        [[nodiscard]] bool isOnViewerThread() const override {
            return std::this_thread::get_id() == viewer_thread_id_;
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
            return lfs::vis::ProjectInfo{};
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

    private:
        lfs::core::Scene scene_;
        std::thread::id viewer_thread_id_;
        std::mutex mutex_;
        std::condition_variable cv_;
        std::deque<WorkItem> work_queue_;
    };

    struct FakeSequencerBackend {
        struct CameraState {
            glm::vec3 eye{0.0f, 0.0f, 5.0f};
            glm::vec3 target{0.0f, 0.0f, 0.0f};
            glm::vec3 up{0.0f, 1.0f, 0.0f};
            float fov_degrees = 60.0f;
        };

        lfs::vis::SequencerController controller;
        lfs::python::SequencerUIStateData ui_state;
        CameraState camera;
        bool visible = false;
        std::string ply_sequence_directory;
        std::vector<float> ply_sequence_load_rates;

        lfs::app::SequencerToolBackend tool_backend() {
            return lfs::app::SequencerToolBackend{
                .ensure_ready = []() -> std::expected<void, std::string> { return {}; },
                .controller = [this]() -> lfs::vis::SequencerController* { return &controller; },
                .is_visible = [this]() { return visible; },
                .set_visible = [this](const bool value) { visible = value; },
                .ui_state = [this]() { return &ui_state; },
                .add_keyframe = [this](const std::optional<float> time) { add_keyframe(time); },
                .update_selected_keyframe = [this]() { update_selected_keyframe(); },
                .select_keyframe = [this](const size_t index) { select_keyframe(index); },
                .go_to_keyframe = [this](const size_t index) { go_to_keyframe(index); },
                .delete_keyframe = [this](const size_t index) { delete_keyframe(index); },
                .set_keyframe_easing = [this](const size_t index, const int easing) { set_keyframe_easing(index, easing); },
                .play_pause = [this]() { controller.togglePlayPause(); },
                .clear = [this]() {
                    controller.clearKeyframes();
                    sync_selected_index(); },
                .save_path = [this](const std::string& path) { return controller.saveToJson(path); },
                .load_path = [this](const std::string& path) {
                    const bool loaded = controller.loadFromJson(path);
                    sync_selected_index();
                    return loaded; },
                .set_playback_speed = [this](const float speed) {
                    controller.setPlaybackSpeed(speed);
                    ui_state.playback_speed = controller.playbackSpeed(); },
                .load_ply_sequence = [this](const std::string& directory, const float fps, bool, bool) -> lfs::Result<void> {
                    ply_sequence_directory = directory;
                    ply_sequence_load_rates.push_back(fps);
                    return {}; },
                .scrub_to_time = [this](const float time, const bool update_camera) {
                    controller.seek(time);
                    if (!update_camera || controller.timeline().realKeyframeCount() == 0)
                        return false;
                    const auto state = controller.currentCameraState();
                    camera.eye = state.position;
                    camera.target = state.position + state.rotation * glm::vec3(0.0f, 0.0f, -1.0f);
                    camera.up = state.rotation * glm::vec3(0.0f, 1.0f, 0.0f);
                    camera.fov_degrees = state.focal_length_mm;
                    return true; },
            };
        }

        lfs::sequencer::KeyframeId add_manual_keyframe(const float time, const glm::vec3 position) {
            const auto id = controller.addKeyframeAtTime(
                lfs::sequencer::Keyframe{
                    .time = time,
                    .position = position,
                    .rotation = lfs::sequencer::IDENTITY_ROTATION,
                    .focal_length_mm = camera.fov_degrees,
                },
                time);
            sync_selected_index();
            return id;
        }

        void set_camera(const lfs::vis::SetViewParams& params) {
            camera.eye = glm::vec3(params.eye[0], params.eye[1], params.eye[2]);
            camera.target = glm::vec3(params.target[0], params.target[1], params.target[2]);
            camera.up = glm::vec3(params.up[0], params.up[1], params.up[2]);
        }

        void set_fov(const float fov_degrees) {
            camera.fov_degrees = fov_degrees;
        }

        std::optional<lfs::vis::ViewInfo> current_view_info() const {
            return lfs::vis::ViewInfo{
                .rotation = {1.0f, 0.0f, 0.0f,
                             0.0f, 1.0f, 0.0f,
                             0.0f, 0.0f, 1.0f},
                .translation = {camera.eye.x, camera.eye.y, camera.eye.z},
                .pivot = {camera.target.x, camera.target.y, camera.target.z},
                .width = 1280,
                .height = 720,
                .fov = camera.fov_degrees,
            };
        }

    private:
        void add_keyframe(const std::optional<float> requested_time) {
            const float time = std::max(
                requested_time.value_or(static_cast<float>(controller.timeline().realKeyframeCount())),
                0.0f);
            controller.addKeyframeAtTime(
                lfs::sequencer::Keyframe{
                    .time = time,
                    .position = camera.eye,
                    .rotation = lfs::sequencer::IDENTITY_ROTATION,
                    .focal_length_mm = camera.fov_degrees,
                },
                time);
            sync_selected_index();
        }

        void update_selected_keyframe() {
            controller.updateSelectedKeyframe(camera.eye, lfs::sequencer::IDENTITY_ROTATION, camera.fov_degrees);
            sync_selected_index();
        }

        void select_keyframe(const size_t index) {
            controller.selectKeyframe(index);
            sync_selected_index();
        }

        void go_to_keyframe(const size_t index) {
            auto& timeline = controller.timeline();
            if (index >= timeline.size())
                return;
            if (!controller.selectKeyframe(index))
                return;
            const auto* const keyframe = timeline.getKeyframe(index);
            if (!keyframe)
                return;
            controller.seek(keyframe->time);
            camera.eye = keyframe->position;
            camera.target = keyframe->position + glm::vec3(0.0f, 0.0f, -1.0f);
            camera.up = glm::vec3(0.0f, 1.0f, 0.0f);
            camera.fov_degrees = keyframe->focal_length_mm;
            sync_selected_index();
        }

        void delete_keyframe(const size_t index) {
            if (!controller.selectKeyframe(index))
                return;
            controller.removeSelectedKeyframe();
            sync_selected_index();
        }

        void set_keyframe_easing(const size_t index, const int easing) {
            controller.setKeyframeEasing(index, static_cast<lfs::sequencer::EasingType>(easing));
            sync_selected_index();
        }

        void sync_selected_index() {
            ui_state.selected_keyframe = controller.selectedKeyframe().has_value()
                                             ? static_cast<int>(controller.selectedKeyframe().value())
                                             : -1;
        }
    };

    class McpSequencerToolsTest : public ::testing::Test {
    protected:
        void SetUp() override {
            unregister_tools();
            lfs::vis::set_view_callback([this]() { return backend_.current_view_info(); });
            lfs::vis::set_set_view_callback([this](const lfs::vis::SetViewParams& params) {
                backend_.set_camera(params);
            });
            lfs::vis::set_set_fov_callback([this](const float fov) {
                backend_.set_fov(fov);
            });
            lfs::app::register_gui_sequencer_tools(
                lfs::mcp::ToolRegistry::instance(),
                &viewer_,
                backend_.tool_backend());
        }

        void TearDown() override {
            lfs::vis::set_view_callback(nullptr);
            lfs::vis::set_set_view_callback(nullptr);
            lfs::vis::set_set_fov_callback(nullptr);
            unregister_tools();
        }

        static void unregister_tools() {
            for (const auto* name : kSequencerToolNames)
                lfs::mcp::ToolRegistry::instance().unregister_tool(name);
        }

        lfs::mcp::McpTool find_tool(const std::string& name) {
            const auto tools = lfs::mcp::ToolRegistry::instance().list_tools();
            const auto it = std::find_if(tools.begin(), tools.end(), [&](const auto& tool) {
                return tool.name == name;
            });
            EXPECT_NE(it, tools.end());
            return *it;
        }

        std::filesystem::path temp_json_path() const {
            return std::filesystem::temp_directory_path() /
                   ("mcp_sequencer_tools_" +
                    std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
                    ".json");
        }

        FakeVisualizer viewer_;
        FakeSequencerBackend backend_;
    };

} // namespace

TEST_F(McpSequencerToolsTest, RegisteredSchemasAreIdOnly) {
    const auto& select_tool = find_tool("sequencer.select_keyframe");
    EXPECT_TRUE(select_tool.input_schema.properties.contains("keyframe_id"));
    EXPECT_FALSE(select_tool.input_schema.properties.contains("keyframe_index"));
    EXPECT_EQ(select_tool.input_schema.required, std::vector<std::string>({"keyframe_id"}));

    const auto& delete_tool = find_tool("sequencer.delete_keyframe");
    EXPECT_TRUE(delete_tool.input_schema.properties.contains("keyframe_id"));
    EXPECT_FALSE(delete_tool.input_schema.properties.contains("keyframe_index"));

    const auto& easing_tool = find_tool("sequencer.set_easing");
    EXPECT_TRUE(easing_tool.input_schema.properties.contains("keyframe_id"));
    EXPECT_FALSE(easing_tool.input_schema.properties.contains("keyframe_index"));

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.select_keyframe",
        json{{"keyframe_index", 0}});
    ASSERT_TRUE(result.contains("error"));
    EXPECT_EQ(result["error"]["code"], "InvalidArgument");
    EXPECT_EQ(result["error"]["details"]["parameter"], "keyframe_id");
    EXPECT_EQ(result["error_message"], "Missing required parameter: keyframe_id");
}

TEST_F(McpSequencerToolsTest, CustomRevealWireValidationAndSharedBinding) {
    namespace shaders = lfs::vis::shaders;
    lfs::core::Scene scene;
    shaders::ShaderService service(scene, {}, [] {});
    backend_.controller.setShaderService(&service);
    const auto asset = lfs::vis::ShaderCommands{service}.createAsset("Reveal", "draft");
    ASSERT_TRUE(asset);
    auto& registry = lfs::mcp::ToolRegistry::instance();
    const auto read = lfs::mcp::tool_to_json(find_tool("sequencer.reveal_get"));
    EXPECT_TRUE(read["annotations"]["readOnlyHint"].get<bool>());
    EXPECT_EQ(read["_meta"]["app.lichtfeld/category"], "sequencer");
    const auto write = lfs::mcp::tool_to_json(find_tool("sequencer.reveal_set"));
    EXPECT_FALSE(write["annotations"]["readOnlyHint"].get<bool>());
    const json clip{{"start", 1}, {"end", 4}, {"softness", .25}, {"effect", 12}, {"shader_id", asset->to_string()}};
    ASSERT_FALSE(registry.call_tool("sequencer.reveal_set", clip).contains("error"));
    EXPECT_EQ(registry.call_tool("sequencer.reveal_get", {})["reveal"], clip);
    for (const auto& patch : std::vector<json>{{{"shader_id", json::array()}},
                                               {{"shader_id", "bad"}},
                                               {{"effect", 2}},
                                               {{"extra", 1}},
                                               {{"softness", -1}}}) {
        auto invalid = clip;
        invalid.update(patch);
        EXPECT_TRUE(registry.call_tool("sequencer.reveal_set", invalid).contains("error"));
        EXPECT_EQ(registry.call_tool("sequencer.reveal_get", {})["reveal"], clip);
    }
    EXPECT_EQ(service.boundAsset({shaders::ShaderSlot::Kind::Reveal, {}}), *asset);
    ASSERT_FALSE(registry.call_tool("sequencer.reveal_remove", {}).contains("error"));
    EXPECT_FALSE(service.boundAsset({shaders::ShaderSlot::Kind::Reveal, {}}));
}

TEST_F(McpSequencerToolsTest, PlaybackSpeedRejectsValuesOutsideControllerRange) {
    const float before = backend_.controller.playbackSpeed();
    for (const float speed : {-1.0f, 0.0f, 4.1f}) {
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
            "sequencer.set_playback_speed", json{{"speed", speed}});
        EXPECT_EQ(result["error"]["code"], "InvalidArgument");
    }
    EXPECT_FLOAT_EQ(backend_.controller.playbackSpeed(), before);
    const auto valid = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.set_playback_speed", json{{"speed", 0.5}});
    EXPECT_TRUE(valid["success"].get<bool>());
    EXPECT_FLOAT_EQ(backend_.controller.playbackSpeed(), 0.5f);
}

TEST_F(McpSequencerToolsTest, PlySequenceLoadRejectsOutOfRangeFpsWithoutSideEffects) {
    for (const double fps : {-1.0, 0.0, 0.5, 241.0, 1.0e100}) {
        SCOPED_TRACE(fps);
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
            "sequencer.load_ply_sequence", json{{"directory", "frames"}, {"fps", fps}});
        EXPECT_EQ(result.value("error", json::object()).value("code", ""), "InvalidArgument");
        EXPECT_NE(result.value("error_message", "").find("fps"), std::string::npos);
        EXPECT_FALSE(backend_.visible);
        EXPECT_TRUE(backend_.ply_sequence_directory.empty());
        EXPECT_TRUE(backend_.ply_sequence_load_rates.empty());
    }
}

TEST_F(McpSequencerToolsTest, PlySequenceLoadPreservesValidAndDefaultFps) {
    for (const float fps : {1.0f, 23.976f, 240.0f}) {
        SCOPED_TRACE(fps);
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
            "sequencer.load_ply_sequence", json{{"directory", "frames"}, {"fps", fps}, {"show_sequencer", false}});
        ASSERT_TRUE(result.value("success", false)) << result.dump();
        ASSERT_FALSE(backend_.ply_sequence_load_rates.empty());
        EXPECT_FLOAT_EQ(backend_.ply_sequence_load_rates.back(), fps);
        EXPECT_EQ(backend_.ply_sequence_directory, "frames");
        EXPECT_FALSE(backend_.visible);
    }
    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.load_ply_sequence", json{{"directory", "other_frames"}});
    ASSERT_TRUE(result.value("success", false)) << result.dump();
    ASSERT_EQ(backend_.ply_sequence_load_rates.size(), 4);
    EXPECT_FLOAT_EQ(backend_.ply_sequence_load_rates.back(), 24.0f);
    EXPECT_EQ(backend_.ply_sequence_directory, "other_frames");
    EXPECT_TRUE(backend_.visible);
}

TEST_F(McpSequencerToolsTest, CameraCommandsRejectDegenerateExplicitUpWithoutSideEffects) {
    const auto id = backend_.add_manual_keyframe(0.0f, {3.0f, 2.0f, 1.0f});
    const auto before = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object());
    const auto camera_before = backend_.camera;
    for (const auto* tool : {"sequencer.add_keyframe", "sequencer.update_keyframe"}) {
        for (const auto& up : {json::array({0.0, 0.0, 0.0}), json::array({0.0, 0.0, 1.0}),
                               json::array({0.0, 0.0, -1.0}), json::array({0.0, 1.0e-8, 1.0})}) {
            SCOPED_TRACE(std::string(tool) + up.dump());
            const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
                tool, json{{"keyframe_id", id}, {"eye", json::array({0, 0, 5})}, {"target", json::array({0, 0, 0})}, {"up", up}, {"fov_degrees", 30.0}});
            EXPECT_EQ(result.value("error", json::object()).value("code", ""), "InvalidArgument");
            EXPECT_NE(result.value("error_message", "").find("up"), std::string::npos);
            EXPECT_EQ(lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object()), before);
            EXPECT_EQ(backend_.camera.eye, camera_before.eye);
            EXPECT_EQ(backend_.camera.target, camera_before.target);
            EXPECT_EQ(backend_.camera.up, camera_before.up);
            EXPECT_FLOAT_EQ(backend_.camera.fov_degrees, camera_before.fov_degrees);
        }
    }
}

TEST_F(McpSequencerToolsTest, CameraCommandsPreserveValidExplicitAndDefaultUp) {
    const auto id = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    for (const auto* tool : {"sequencer.add_keyframe", "sequencer.update_keyframe"}) {
        backend_.visible = false;
        for (const auto& up : {json::array({0.0, 1.0, 0.0}), json::array({1.0, 1.0, 0.0}),
                               json::array({0.0, 2.0, 0.0}), json::array({0.0, 1.0, 1.0})}) {
            const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
                tool, json{{"keyframe_id", id}, {"eye", json::array({0, 0, 5})}, {"target", json::array({0, 0, 0})}, {"up", up}, {"show_sequencer", false}});
            ASSERT_TRUE(result.value("success", false)) << result.dump();
            EXPECT_EQ(backend_.camera.up, glm::vec3(up[0].get<float>(), up[1].get<float>(), up[2].get<float>()));
            EXPECT_FALSE(backend_.visible);
        }
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
            tool, json{{"keyframe_id", id}, {"eye", json::array({0, 5, 0})}, {"target", json::array({0, 0, 0})}});
        ASSERT_TRUE(result.value("success", false)) << result.dump();
        EXPECT_EQ(backend_.camera.up, glm::vec3(0.0f, 1.0f, 0.0f));
    }
}

TEST_F(McpSequencerToolsTest, AddKeyframeRejectsCoincidentCameraView) {
    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.add_keyframe",
        json{{"eye", json::array({1.0, 2.0, 3.0})}, {"target", json::array({1.0, 2.0, 3.0})}});
    EXPECT_EQ(result["error"]["code"], "InvalidArgument");
    EXPECT_EQ(result["error_message"], "Camera eye and target must not coincide");
    EXPECT_EQ(backend_.controller.timeline().realKeyframeCount(), 0u);
}

TEST_F(McpSequencerToolsTest, GetUsesStableIdsAndSkipsLoopPoint) {
    const auto id_a = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    const auto id_b = backend_.add_manual_keyframe(1.0f, {1.0f, 2.0f, 3.0f});
    backend_.controller.selectKeyframeById(id_b);
    backend_.controller.setLoopMode(lfs::vis::LoopMode::LOOP);
    backend_.visible = true;

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object());

    ASSERT_TRUE(result["success"].get<bool>());
    EXPECT_EQ(result["selected_keyframe_id"], id_b);
    EXPECT_FALSE(result.contains("selected_keyframe"));
    EXPECT_EQ(result["keyframe_count"], 2);
    ASSERT_EQ(result["keyframes"].size(), 2);
    EXPECT_EQ(result["keyframes"][0]["id"], id_a);
    EXPECT_EQ(result["keyframes"][1]["id"], id_b);
    EXPECT_FALSE(result["keyframes"][0].contains("index"));
    EXPECT_FALSE(result["keyframes"][1].contains("index"));
}

TEST_F(McpSequencerToolsTest, GetTreatsClipOnlyTimelineAsNonEmpty) {
    auto clip = std::make_unique<lfs::sequencer::AnimationClip>("clip-only");
    clip->addTrack(lfs::sequencer::ValueType::Float, "camera.exposure");
    backend_.controller.timeline().setAnimationClip(std::move(clip));

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object());

    ASSERT_TRUE(result["success"].get<bool>());
    EXPECT_TRUE(result["has_keyframes"].get<bool>());
    EXPECT_EQ(result["keyframe_count"], 0);
    EXPECT_TRUE(result["keyframes"].empty());
}

TEST_F(McpSequencerToolsTest, SelectKeyframeResolvesByIdAfterReorder) {
    const auto id_a = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    const auto id_b = backend_.add_manual_keyframe(1.0f, {1.0f, 0.0f, 0.0f});
    const auto id_c = backend_.add_manual_keyframe(2.0f, {2.0f, 0.0f, 0.0f});
    backend_.controller.setKeyframeTimeById(id_a, 5.0f);
    backend_.controller.setKeyframeTimeById(id_c, -1.0f);

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.select_keyframe",
        json{{"keyframe_id", id_a}});

    ASSERT_TRUE(result["success"].get<bool>());
    EXPECT_EQ(result["selected_keyframe_id"], id_a);
    EXPECT_TRUE(backend_.visible);
    ASSERT_TRUE(backend_.controller.selectedKeyframeId().has_value());
    EXPECT_EQ(*backend_.controller.selectedKeyframeId(), id_a);
    EXPECT_NE(id_b, id_c);
}

TEST_F(McpSequencerToolsTest, SetEasingRejectsOutOfRangeNumbersWithoutChangingKeyframes) {
    const auto id = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    const auto before = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object());
    for (const int64_t easing : {-1LL, 4LL, 99LL, 4294967296LL}) {
        SCOPED_TRACE(easing);
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
            "sequencer.set_easing", json{{"keyframe_id", id}, {"easing", easing}});
        EXPECT_EQ(result.value("error", json::object()).value("code", ""), "InvalidArgument");
        EXPECT_NE(result.value("error_message", "").find("easing"), std::string::npos);
        EXPECT_EQ(lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object()), before);
    }
}

TEST_F(McpSequencerToolsTest, FractionalKeyframeIdCannotMutateAnyCommand) {
    auto& registry = lfs::mcp::ToolRegistry::instance();
    for (const auto* command : {"sequencer.delete_keyframe", "sequencer.update_keyframe",
                                "sequencer.select_keyframe", "sequencer.go_to_keyframe", "sequencer.set_easing"}) {
        SCOPED_TRACE(command);
        backend_.controller.clear();
        backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
        backend_.add_manual_keyframe(1.0f, {1.0f, 0.0f, 0.0f});
        backend_.add_manual_keyframe(2.0f, {2.0f, 0.0f, 0.0f});
        const auto before = registry.call_tool("sequencer.get", json::object());
        const auto result = registry.call_tool(command, json{{"keyframe_id", 2.5}, {"easing", "ease_out"}});
        EXPECT_EQ(result.value("error", json::object()).value("code", ""), "InvalidArgument");
        EXPECT_EQ(registry.call_tool("sequencer.get", json::object()), before);
    }
}

TEST_F(McpSequencerToolsTest, FractionalPlyFrameCannotMovePlayhead) {
    backend_.controller.setPlySequence("sequence", "sequence", {"0.ply", "1.ply", "2.ply", "3.ply"},
                                       {"0", "1", "2", "3"}, 24.0f);
    backend_.controller.seek(3.0f / 24.0f);
    auto& registry = lfs::mcp::ToolRegistry::instance();
    const auto before = registry.call_tool("sequencer.get", json::object());
    const auto result = registry.call_tool("sequencer.scrub", json{{"frame", 1.5}});
    EXPECT_EQ(result.value("error", json::object()).value("code", ""), "InvalidArgument");
    EXPECT_FLOAT_EQ(backend_.controller.playhead(), 3.0f / 24.0f);
    EXPECT_EQ(registry.call_tool("sequencer.get", json::object()), before);
    for (const auto& frame : {json(2), json(2.0), json("2")}) {
        const auto valid = registry.call_tool("sequencer.scrub", json{{"frame", frame}});
        ASSERT_TRUE(valid.value("success", false));
        EXPECT_FLOAT_EQ(backend_.controller.playhead(), 2.0f / 24.0f);
    }
}

TEST_F(McpSequencerToolsTest, SetEasingRejectsFractionalModesWithoutChangingState) {
    const auto id = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    backend_.add_manual_keyframe(1.0f, {1.0f, 0.0f, 0.0f});
    for (const double easing : {0.5, 1.5, 2.7, 2.9999999999999996}) {
        SCOPED_TRACE(easing);
        backend_.controller.setKeyframeEasingById(id, lfs::sequencer::EasingType::EASE_IN_OUT);
        const auto before = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object());
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
            "sequencer.set_easing", json{{"keyframe_id", id}, {"easing", easing}});
        EXPECT_EQ(result.value("error", json::object()).value("code", ""), "InvalidArgument");
        EXPECT_NE(result.value("error_message", "").find("easing"), std::string::npos);
        EXPECT_EQ(lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object()), before);
    }
}

TEST_F(McpSequencerToolsTest, SetEasingPreservesAllNumericAndNamedModes) {
    const auto id = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    const std::array<const char*, 4> names = {"linear", "ease_in", "ease_out", "ease_in_out"};
    for (size_t mode = 0; mode < names.size(); ++mode) {
        for (const auto& easing : {json(mode), json(static_cast<double>(mode)), json(names[mode])}) {
            SCOPED_TRACE(easing.dump());
            backend_.controller.setKeyframeEasingById(
                id, static_cast<lfs::sequencer::EasingType>((mode + 1) % names.size()));
            const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
                "sequencer.set_easing", json{{"keyframe_id", id}, {"easing", easing}});
            ASSERT_TRUE(result.value("success", false)) << result.dump();
            EXPECT_EQ(result["keyframes"][0]["easing"], mode);
            EXPECT_EQ(result["keyframes"][0]["easing_name"], names[mode]);
            EXPECT_EQ(backend_.controller.timeline().getKeyframeById(id)->easing,
                      static_cast<lfs::sequencer::EasingType>(mode));
        }
    }
}

TEST_F(McpSequencerToolsTest, DeleteAcceptsTheFirstKeyframeAndTheOnlyKeyframe) {
    auto& registry = lfs::mcp::ToolRegistry::instance();
    const auto first = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    const auto second = backend_.add_manual_keyframe(1.0f, {1.0f, 0.0f, 0.0f});
    for (const auto id : {first, second}) {
        const auto result = registry.call_tool("sequencer.delete_keyframe", json{{"keyframe_id", id}});
        EXPECT_TRUE(result.value("success", false)) << result.dump();
        EXPECT_EQ(backend_.controller.timeline().getKeyframeById(id), nullptr);
    }
    EXPECT_EQ(backend_.controller.timeline().realKeyframeCount(), 0u);
}
TEST_F(McpSequencerToolsTest, SetEasingCommandLatency) {
    const auto id = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    auto& registry = lfs::mcp::ToolRegistry::instance();
    std::vector<double> timings;
    json args{{"keyframe_id", id}, {"easing", 0}};
    for (int batch = 0; batch < 7; ++batch) {
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 1000; ++i) {
            args["easing"] = i % 4;
            const auto result = registry.call_tool("sequencer.set_easing", args);
            ASSERT_TRUE(result.value("success", false));
            ASSERT_EQ(result["keyframes"][0]["easing"], i % 4);
        }
        timings.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / 1000);
    }
    std::sort(timings.begin(), timings.end());
    RecordProperty("median_easing_us", std::to_string(timings[3]));
}

TEST_F(McpSequencerToolsTest, SetEasingAndDeleteResolveByIdAfterReorder) {
    const auto id_a = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    const auto id_b = backend_.add_manual_keyframe(1.0f, {1.0f, 0.0f, 0.0f});
    const auto id_c = backend_.add_manual_keyframe(2.0f, {2.0f, 0.0f, 0.0f});
    backend_.controller.setKeyframeTimeById(id_a, 3.0f);
    backend_.controller.setKeyframeTimeById(id_c, -2.0f);

    const auto easing_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.set_easing",
        json{{"keyframe_id", id_a}, {"easing", "ease_out"}});
    ASSERT_TRUE(easing_result["success"].get<bool>());
    ASSERT_NE(backend_.controller.timeline().getKeyframeById(id_a), nullptr);
    EXPECT_EQ(
        backend_.controller.timeline().getKeyframeById(id_a)->easing,
        lfs::sequencer::EasingType::EASE_OUT);

    const auto delete_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.delete_keyframe",
        json{{"keyframe_id", id_a}});
    ASSERT_TRUE(delete_result["success"].get<bool>());
    EXPECT_EQ(backend_.controller.timeline().getKeyframeById(id_a), nullptr);
    EXPECT_EQ(delete_result["keyframe_count"], 2);
    EXPECT_EQ(delete_result["keyframes"][0]["id"], id_c);
    EXPECT_EQ(delete_result["keyframes"][1]["id"], id_b);
}

TEST_F(McpSequencerToolsTest, ClearPreservesLoadedPlySequence) {
    const auto uuid = lfs::core::generate_uuid_v4();
    backend_.controller.setPlySequence("frames", "sequence", {"frame_0.ply", "frame_1.ply"},
                                       {"frame_0", "frame_1"}, 5.0f, uuid);
    backend_.add_manual_keyframe(0.0f, glm::vec3(0.0f));
    backend_.add_manual_keyframe(1.0f, glm::vec3(1.0f));

    for (int repeat = 0; repeat < 2; ++repeat) {
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.clear", json::object());
        ASSERT_TRUE(result["success"].get<bool>());
        EXPECT_EQ(result["keyframe_count"], 0);
        EXPECT_TRUE(result["selected_keyframe_id"].is_null());
        EXPECT_TRUE(result["has_ply_sequence"].get<bool>());
        EXPECT_EQ(result["ply_sequence_frame_count"], 2);
        EXPECT_EQ(result["ply_sequence_uuid"], uuid.to_string());
        EXPECT_EQ(result["ply_sequence_node"], "sequence");
        EXPECT_EQ(result["ply_sequence_fps"], 5.0f);
    }
}

TEST_F(McpSequencerToolsTest, RejectedPlySequenceLoadReportsErrorAndPreservesState) {
    backend_.controller.setPlySequence("existing", "sequence", {"frame_0.ply", "frame_1.ply"},
                                       {"frame_0", "frame_1"}, 24.0f);
    backend_.controller.seek(1.0f / 24.0f);
    const auto before = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object());
    auto backend = backend_.tool_backend();
    backend.load_ply_sequence = [](const std::string&, float, bool, bool) -> lfs::Result<void> {
        return lfs::Result<void>::failure(lfs::make_error(lfs::ErrorInit{
            .code = lfs::ErrorCode::InvalidArgument,
            .domain = lfs::ErrorDomain::IO,
            .user_message = "PLY sequence path is not a directory",
            .detection = LFS_SOURCE_SITE_CURRENT()}));
    };
    unregister_tools();
    lfs::app::register_gui_sequencer_tools(lfs::mcp::ToolRegistry::instance(), &viewer_, backend);
    for (const auto* directory : {"missing-a", "missing-b"}) {
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
            "sequencer.load_ply_sequence", json{{"directory", directory}, {"show_sequencer", false}});
        EXPECT_TRUE(result.contains("error"));
        EXPECT_FALSE(result.value("success", false));
        if (result.contains("error"))
            EXPECT_EQ(result["error"]["message"], "PLY sequence path is not a directory");
        EXPECT_EQ(lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object()), before);
    }
}

TEST_F(McpSequencerToolsTest, SuccessfulPlySequenceLoadPreservesResponseContract) {
    auto backend = backend_.tool_backend();
    std::vector<bool> requested_order;
    backend.load_ply_sequence = [this, &requested_order](const std::string& directory, float fps, bool numbered_order, bool) -> lfs::Result<void> {
        requested_order.push_back(numbered_order);
        backend_.controller.setPlySequence(directory, "sequence", {"frame_0.ply", "frame_1.ply"},
                                           {"frame_0", "frame_1"}, fps);
        return {};
    };
    unregister_tools();
    lfs::app::register_gui_sequencer_tools(lfs::mcp::ToolRegistry::instance(), &viewer_, backend);
    for (const bool numbered : {true, false}) {
        const float fps = numbered ? 24.0f : 5.0f;
        json args{{"directory", "frames"}, {"fps", fps}, {"show_sequencer", false}};
        if (!numbered)
            args["numbered_order"] = false;
        const auto result = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.load_ply_sequence", args);
        EXPECT_FALSE(result.contains("error"));
        EXPECT_TRUE(result.value("success", false));
        auto expected = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.get", json::object());
        expected["directory"] = "frames";
        EXPECT_EQ(result, expected);
        EXPECT_EQ(result["ply_sequence_fps"], fps);
        EXPECT_EQ(result["ply_sequence_frame_count"], 2);
    }
    EXPECT_EQ(requested_order, (std::vector<bool>{true, false}));
    unregister_tools();
}

// Without an explicit time a keyframe lands at the playhead, and seeking is clamped to
// the clip duration, so scripted paths could not place a keyframe past the clip end at
// all -- successive adds collapsed onto the clamped playhead. Catches dropping the
// argument anywhere between the tool schema and the backend callback.
TEST_F(McpSequencerToolsTest, AddKeyframeHonoursExplicitTimePastTheClipEnd) {
    const float beyond_clip = backend_.controller.timeline().clipDuration() + 25.0f;

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.add_keyframe",
        json{
            {"time", beyond_clip},
            {"eye", json::array({4.0f, 5.0f, 6.0f})},
            {"target", json::array({0.0f, 0.0f, 0.0f})},
            {"show_sequencer", false},
        });

    ASSERT_TRUE(result["success"].get<bool>());
    ASSERT_EQ(result["keyframe_count"], 1);
    const auto id = result["keyframes"][0]["id"].get<lfs::sequencer::KeyframeId>();
    const auto* const keyframe = backend_.controller.timeline().getKeyframeById(id);
    ASSERT_NE(keyframe, nullptr);
    EXPECT_FLOAT_EQ(keyframe->time, beyond_clip);
    EXPECT_GE(backend_.controller.timeline().clipDuration(), beyond_clip);
}

TEST_F(McpSequencerToolsTest, AddKeyframeRejectsNegativeTime) {
    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.add_keyframe",
        json{{"time", -1.0f}, {"show_sequencer", false}});

    EXPECT_TRUE(result.contains("error"));
    EXPECT_EQ(backend_.controller.timeline().realKeyframeCount(), 0u);
}

TEST_F(McpSequencerToolsTest, AddUpdateAndGoToUseCurrentCameraAndStableIds) {
    const auto add_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.add_keyframe",
        json{
            {"eye", json::array({1.0f, 2.0f, 3.0f})},
            {"target", json::array({0.0f, 0.0f, 0.0f})},
            {"fov_degrees", 55.0f},
            {"show_sequencer", false},
        });
    ASSERT_TRUE(add_result["success"].get<bool>());
    ASSERT_EQ(add_result["keyframe_count"], 1);
    const auto keyframe_id = add_result["keyframes"][0]["id"].get<lfs::sequencer::KeyframeId>();
    EXPECT_FALSE(backend_.visible);

    const auto update_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.update_keyframe",
        json{
            {"keyframe_id", keyframe_id},
            {"eye", json::array({7.0f, 8.0f, 9.0f})},
            {"target", json::array({1.0f, 1.0f, 1.0f})},
            {"fov_degrees", 42.0f},
            {"show_sequencer", false},
        });
    ASSERT_TRUE(update_result["success"].get<bool>());
    const auto* const keyframe = backend_.controller.timeline().getKeyframeById(keyframe_id);
    ASSERT_NE(keyframe, nullptr);
    EXPECT_FLOAT_EQ(keyframe->position.x, 7.0f);
    EXPECT_FLOAT_EQ(keyframe->position.y, 8.0f);
    EXPECT_FLOAT_EQ(keyframe->position.z, 9.0f);
    EXPECT_FLOAT_EQ(keyframe->focal_length_mm, 42.0f);

    const auto go_to_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.go_to_keyframe",
        json{{"keyframe_id", keyframe_id}, {"show_sequencer", false}});
    ASSERT_TRUE(go_to_result["success"].get<bool>());
    EXPECT_EQ(go_to_result["selected_keyframe_id"], keyframe_id);
    EXPECT_EQ(go_to_result["camera"]["eye"], json::array({7.0f, 8.0f, 9.0f}));
    EXPECT_FLOAT_EQ(go_to_result["camera"]["fov_degrees"].get<float>(), 42.0f);
}

TEST_F(McpSequencerToolsTest, ScrubPreservesCameraByDefault) {
    backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    backend_.add_manual_keyframe(2.0f, {10.0f, 0.0f, 0.0f});
    const auto camera_before = backend_.camera;

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.scrub",
        json{{"time", 1.0f}});

    ASSERT_TRUE(result["success"].get<bool>());
    EXPECT_FLOAT_EQ(backend_.controller.playhead(), 1.0f);
    EXPECT_FALSE(result["camera_updated"].get<bool>());
    EXPECT_EQ(backend_.camera.eye, camera_before.eye);
    EXPECT_EQ(backend_.camera.target, camera_before.target);
    EXPECT_FLOAT_EQ(backend_.camera.fov_degrees, camera_before.fov_degrees);
}

TEST_F(McpSequencerToolsTest, ScrubCanUpdateCameraWhilePanelIsHidden) {
    const auto first = backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    const auto second = backend_.add_manual_keyframe(2.0f, {10.0f, 0.0f, 0.0f});
    ASSERT_TRUE(backend_.controller.updateKeyframeById(
        first, {0.0f, 0.0f, 0.0f}, lfs::sequencer::IDENTITY_ROTATION, 40.0f));
    ASSERT_TRUE(backend_.controller.updateKeyframeById(
        second, {10.0f, 0.0f, 0.0f}, lfs::sequencer::IDENTITY_ROTATION, 80.0f));
    backend_.visible = false;
    backend_.ui_state.follow_playback = false;

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.scrub",
        json{{"time", 1.0f}, {"update_camera", true}});

    ASSERT_TRUE(result["success"].get<bool>());
    EXPECT_TRUE(result["camera_updated"].get<bool>());
    EXPECT_FALSE(backend_.visible);
    EXPECT_FALSE(backend_.ui_state.follow_playback);
    EXPECT_FLOAT_EQ(backend_.camera.eye.x, 5.0f);
    EXPECT_FLOAT_EQ(backend_.camera.eye.y, 0.0f);
    EXPECT_FLOAT_EQ(backend_.camera.eye.z, 0.0f);
    EXPECT_FLOAT_EQ(backend_.camera.target.x, 5.0f);
    EXPECT_FLOAT_EQ(backend_.camera.target.y, 0.0f);
    EXPECT_FLOAT_EQ(backend_.camera.target.z, -1.0f);
    EXPECT_FLOAT_EQ(backend_.camera.fov_degrees, 60.0f);
}

TEST_F(McpSequencerToolsTest, ScrubDoesNotInventCameraWithoutCameraKeyframes) {
    const auto camera_before = backend_.camera;

    const auto result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.scrub",
        json{{"time", 1.0f}, {"update_camera", true}});

    ASSERT_TRUE(result["success"].get<bool>());
    EXPECT_FALSE(result["camera_updated"].get<bool>());
    EXPECT_EQ(backend_.camera.eye, camera_before.eye);
    EXPECT_EQ(backend_.camera.target, camera_before.target);
    EXPECT_FLOAT_EQ(backend_.camera.fov_degrees, camera_before.fov_degrees);
}

TEST_F(McpSequencerToolsTest, ScrubReportsPendingFailedAndDisplayedFrames) {
    backend_.controller.setPlySequence("sequence", "sequence",
                                       {"frame_0.ply", "frame_1.ply"}, {"frame_0", "frame_1"}, 1.0f);
    json status = {{"requested_frame", 1}, {"displayed_frame", 0}, {"on_target", false}, {"requested_frame_failed", false}, {"failed", 0}};
    auto backend = backend_.tool_backend();
    backend.ply_sequence_status = [&] { return status.dump(); };
    unregister_tools();
    lfs::app::register_gui_sequencer_tools(lfs::mcp::ToolRegistry::instance(), &viewer_, backend);
    const auto scrub = [&] {
        return lfs::mcp::ToolRegistry::instance().call_tool("sequencer.scrub", json{{"frame", 1}});
    };

    auto result = scrub();
    EXPECT_FALSE(result.value("success", true));
    EXPECT_TRUE(result.value("pending", false));
    EXPECT_FALSE(result.contains("error"));
    EXPECT_EQ(result["ply_player"]["displayed_frame"], 0);
    EXPECT_FLOAT_EQ(backend_.controller.playhead(), 1.0f);

    // A failed prefetch of another frame must not fail this request.
    status["failed"] = 7;
    result = scrub();
    EXPECT_TRUE(result.value("pending", false));
    EXPECT_FALSE(result.contains("error"));

    status["requested_frame_failed"] = true;
    result = scrub();
    EXPECT_FALSE(result.value("success", true));
    EXPECT_FALSE(result.value("pending", true));
    ASSERT_TRUE(result.contains("error"));
    EXPECT_NE(result["error"]["message"].get<std::string>().find("frame 1"), std::string::npos);
    EXPECT_EQ(result["ply_player"]["displayed_frame"], 0);

    // A successful retry restores the normal response despite old failure counts.
    status["requested_frame_failed"] = false;
    status["displayed_frame"] = 1;
    status["on_target"] = true;
    result = scrub();
    EXPECT_TRUE(result.value("success", false));
    EXPECT_FALSE(result.value("pending", true));
    EXPECT_FALSE(result.contains("error"));
}

TEST_F(McpSequencerToolsTest, PlaybackAndPersistenceToolsRoundTripState) {
    backend_.add_manual_keyframe(0.0f, {0.0f, 0.0f, 0.0f});
    backend_.add_manual_keyframe(1.0f, {1.0f, 1.0f, 1.0f});

    const auto speed_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.set_playback_speed",
        json{{"speed", 2.75f}});
    ASSERT_TRUE(speed_result["success"].get<bool>());
    EXPECT_FLOAT_EQ(speed_result["playback_speed"].get<float>(), 2.75f);
    EXPECT_FLOAT_EQ(backend_.controller.playbackSpeed(), 2.75f);

    const auto play_result = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.play_pause", json::object());
    ASSERT_TRUE(play_result["success"].get<bool>());
    EXPECT_TRUE(play_result["toggled"].get<bool>());
    EXPECT_TRUE(backend_.controller.isPlaying());

    const auto path = temp_json_path();
    const auto save_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.save_path",
        json{{"path", path.string()}});
    ASSERT_TRUE(save_result["success"].get<bool>());
    EXPECT_TRUE(std::filesystem::exists(path));

    const auto clear_result = lfs::mcp::ToolRegistry::instance().call_tool("sequencer.clear", json::object());
    ASSERT_TRUE(clear_result["success"].get<bool>());
    EXPECT_EQ(clear_result["keyframe_count"], 0);

    const auto load_result = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.load_path",
        json{{"path", path.string()}, {"show_sequencer", false}});
    ASSERT_TRUE(load_result["success"].get<bool>());
    EXPECT_EQ(load_result["keyframe_count"], 2);

    std::filesystem::remove(path);
}

TEST_F(McpSequencerToolsTest, SetPlySourcePlaybackValidatesArguments) {
    auto backend = backend_.tool_backend();
    std::string last_uuid;
    std::optional<size_t> last_frame;
    std::optional<bool> last_playing;
    backend.set_ply_source_playback = [&](const std::string& uuid, const std::optional<size_t> frame,
                                          const std::optional<bool> playing) {
        last_uuid = uuid;
        last_frame = frame;
        last_playing = playing;
        return true;
    };
    unregister_tools();
    lfs::app::register_gui_sequencer_tools(lfs::mcp::ToolRegistry::instance(), &viewer_, backend);

    EXPECT_TRUE(lfs::mcp::ToolRegistry::instance()
                    .call_tool("sequencer.set_ply_source_playback", json::object())
                    .contains("error"));
    EXPECT_TRUE(lfs::mcp::ToolRegistry::instance()
                    .call_tool("sequencer.set_ply_source_playback", json{{"uuid", ""}})
                    .contains("error"));
    EXPECT_TRUE(lfs::mcp::ToolRegistry::instance()
                    .call_tool("sequencer.set_ply_source_playback", json{{"uuid", "abc"}, {"frame", -1}})
                    .contains("error"));
    EXPECT_TRUE(lfs::mcp::ToolRegistry::instance()
                    .call_tool("sequencer.set_ply_source_playback", json{{"uuid", "abc"}, {"playing", "yes"}})
                    .contains("error"));
    EXPECT_TRUE(last_uuid.empty());

    const auto ok = lfs::mcp::ToolRegistry::instance().call_tool(
        "sequencer.set_ply_source_playback", json{{"uuid", "abc"}, {"frame", 3}, {"playing", true}});
    EXPECT_FALSE(ok.contains("error"));
    EXPECT_EQ(last_uuid, "abc");
    EXPECT_EQ(last_frame, std::optional<size_t>{3});
    EXPECT_EQ(last_playing, std::optional<bool>{true});
    unregister_tools();
}
