/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/error_bus.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/tensor.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_manager.hpp"
#include "gui/video_drop_choice.hpp"
#include "input/input_controller.hpp"
#include "internal/viewport.hpp"
#include "licht_test_support.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "screen/screen_service.hpp"
#include "test_view_targets.hpp"
#include "tools/tool_base.hpp"
#include "visualizer_impl.hpp"

#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>

namespace lfs::vis {

    namespace {
        class InputControllerDatasetLoadTest : public ::testing::Test {
        protected:
            void SetUp() override {
                ASSERT_TRUE(lfs::event::LocalizationManager::getInstance().initialize(
                    (std::filesystem::path(PROJECT_ROOT_PATH) / "src/visualizer/gui/resources/locales").string()));
                lfs::event::EventBridge::instance().clear_all();
                services().clear();
                gui::guiFocusState().reset();
                environment_path_ = std::filesystem::temp_directory_path() / "drag_drop_environment.hdr";
                std::ofstream file(environment_path_, std::ios::binary);
                file << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 1\n";
                const unsigned char pixel[] = {64, 128, 192, 129};
                file.write(reinterpret_cast<const char*>(pixel), sizeof(pixel));
            }

            void expectNoImmediateVideoAction() {
                core::events::cmd::ShowVideoExtractor::when([](const auto&) {
                    ADD_FAILURE() << "Unexpected direct video extraction";
                });
                core::events::cmd::OpenSlamCapture::when([](const auto&) {
                    ADD_FAILURE() << "Unexpected direct camera tracking";
                });
            }

            void TearDown() override {
                std::filesystem::remove(environment_path_);
                gui::guiFocusState().reset();
                services().clear();
                lfs::event::EventBridge::instance().clear_all();
            }
            std::filesystem::path environment_path_;
        };

        std::shared_ptr<core::PointCloud> makePointCloud(const std::vector<float>& positions) {
            auto means = core::Tensor::from_vector(
                positions,
                {positions.size() / 3, size_t{3}},
                core::Device::CPU);
            auto colors = core::Tensor::from_vector(
                std::vector<float>(positions.size(), 1.0f),
                {positions.size() / 3, size_t{3}},
                core::Device::CPU);
            return std::make_shared<core::PointCloud>(std::move(means), std::move(colors));
        }
    } // namespace

    // Dataset load deliberately resets to the home pose instead of framing the
    // scene (b8f9d6b8 "revert cam to home pos at dataloading").
    TEST_F(InputControllerDatasetLoadTest, DatasetLoadResetsCameraToHome) {
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};
        SceneManager scene_manager;
        scene_manager.getScene().addPointCloud(
            "points",
            makePointCloud({
                0.0f,
                0.0f,
                0.0f,
                0.0f,
                2.0f,
                4.0f,
            }));

        lfs::vis::TestViewTargets tool_context_views{viewport};

        ToolContext tool_context(nullptr, &scene_manager, &tool_context_views, nullptr);
        controller.setToolContext(&tool_context);

        viewport.camera.home_t = glm::vec3(123.0f, 456.0f, 789.0f);
        viewport.camera.home_pivot = glm::vec3(10.0f, 20.0f, 30.0f);
        viewport.camera.home_R = glm::mat3(1.0f);
        viewport.camera.t = glm::vec3(-3.0f, 4.0f, 12.0f);
        viewport.camera.pivot = glm::vec3(1.0f, 1.0f, 1.0f);
        viewport.camera.R = glm::mat3(1.0f);

        core::events::state::DatasetLoadCompleted{
            .path = {},
            .success = true,
            .error = std::nullopt,
            .num_images = 0,
            .num_points = 2,
            .preserve_view = true}
            .emit();
        EXPECT_EQ(viewport.camera.t, glm::vec3(-3.0f, 4.0f, 12.0f));
        EXPECT_EQ(viewport.camera.pivot, glm::vec3(1.0f));

        core::events::state::DatasetLoadCompleted{
            .path = {},
            .success = true,
            .error = std::nullopt,
            .num_images = 0,
            .num_points = 2,
        }
            .emit();

        EXPECT_EQ(viewport.camera.t, viewport.camera.home_t);
        EXPECT_EQ(viewport.camera.pivot, viewport.camera.home_pivot);
        EXPECT_EQ(viewport.camera.home_t, glm::vec3(123.0f, 456.0f, 789.0f));
        EXPECT_EQ(viewport.camera.home_pivot, glm::vec3(10.0f, 20.0f, 30.0f));
    }

    TEST_F(InputControllerDatasetLoadTest, DroppedHdrUpdatesEnvironmentRenderSettings) {
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        services().set(&rendering_manager);

        const auto drop_path = std::filesystem::temp_directory_path() / "drag_drop_environment.hdr";
        controller.handleFileDrop({lfs::core::path_to_utf8(drop_path)});

        const auto settings = rendering_manager.getSettings();
        EXPECT_EQ(settings.environment_mode, EnvironmentBackgroundMode::Equirectangular);
        EXPECT_EQ(lfs::core::utf8_to_path(settings.environment_map_path), drop_path);
    }

    TEST_F(InputControllerDatasetLoadTest, InvalidEnvironmentDropKeepsPreviousSettings) {
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        services().set(&rendering_manager);
        const auto previous = rendering_manager.getSettings();
        const auto path = std::filesystem::temp_directory_path() / "invalid_drop_environment.hdr";
        std::filesystem::remove(path);
        for (const auto& contents : {std::optional<std::string>{}, std::optional<std::string>{""},
                                     std::optional<std::string>{std::string(5000, 'x')}}) {
            SCOPED_TRACE(contents ? std::to_string(contents->size()) : "missing");
            if (contents) {
                std::ofstream file(path, std::ios::binary);
                file << *contents;
            }
            controller.handleFileDrop({lfs::core::path_to_utf8(path)});
            const auto actual = rendering_manager.getSettings();
            EXPECT_EQ(actual.environment_map_path, previous.environment_map_path);
            EXPECT_EQ(actual.environment_mode, previous.environment_mode);
        }
        std::filesystem::remove(path);
    }

    TEST_F(InputControllerDatasetLoadTest, UserEnvironmentChangesAreAtomicAndReportErrors) {
        class Consumer final : public lfs::NativeErrorConsumer {
        public:
            void on_error(const lfs::ErrorNotification& notification,
                          const lfs::ErrorDeliveryInfo&) noexcept override {
                ++count;
                code = notification.error.code();
                surface = notification.surface;
            }
            int count = 0;
            lfs::ErrorCode code = lfs::ErrorCode::Internal;
            lfs::ErrorSurface surface = lfs::ErrorSurface::StatusOnly;
        } consumer;
        auto subscription = lfs::ErrorBus::instance().subscribe(consumer);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto valid = manager.getSettings();
        valid.environment_mode = EnvironmentBackgroundMode::Equirectangular;
        valid.environment_map_path = lfs::core::path_to_utf8(environment_path_);
        ASSERT_TRUE(manager.updateSettingsFromUser(valid));
        EXPECT_EQ(consumer.count, 0);
        auto invalid = valid;
        invalid.environment_map_path.clear();
        invalid.environment_exposure = 3.0f;
        const auto result = manager.updateSettingsFromUser(invalid);
        ASSERT_FALSE(result);
        EXPECT_EQ(result.error().code(), lfs::ErrorCode::InvalidArgument);
        EXPECT_EQ(consumer.count, 1);
        EXPECT_EQ(consumer.surface, lfs::ErrorSurface::Toast);
        EXPECT_EQ(manager.getSettings().environment_map_path, valid.environment_map_path);
        EXPECT_EQ(manager.getSettings().environment_exposure, valid.environment_exposure);

        valid.environment_rotation_degrees = 90.0f;
        valid.environment_exposure = 2.0f;
        // Changing other settings must not reopen an already selected map.
        std::filesystem::remove(environment_path_);
        ASSERT_TRUE(manager.updateSettingsFromUser(valid));
        EXPECT_EQ(manager.getSettings().environment_rotation_degrees, 90.0f);
        EXPECT_EQ(manager.getSettings().environment_exposure, 2.0f);
        valid.environment_mode = EnvironmentBackgroundMode::SolidColor;
        ASSERT_TRUE(manager.updateSettingsFromUser(valid));
        EXPECT_EQ(manager.getSettings().environment_mode, EnvironmentBackgroundMode::SolidColor);
        EXPECT_EQ(consumer.count, 1);
    }

    TEST_F(InputControllerDatasetLoadTest, InternalSettingsRestoreDoesNotValidateEnvironmentFiles) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto settings = manager.getSettings();
        settings.environment_mode = EnvironmentBackgroundMode::Equirectangular;
        settings.environment_map_path = "unavailable_saved_environment.hdr";
        manager.updateSettings(settings);
        EXPECT_EQ(manager.getSettings().environment_map_path, settings.environment_map_path);
        EXPECT_EQ(manager.getSettings().environment_mode, settings.environment_mode);
        settings.environment_exposure = 1.0f;
        EXPECT_TRUE(manager.updateSettingsFromUser(settings));
        EXPECT_EQ(manager.getSettings().environment_exposure, 1.0f);
    }

    TEST_F(InputControllerDatasetLoadTest, RestoringMissingEnvironmentMapReportsWithoutDroppingSettings) {
        class Consumer final : public lfs::NativeErrorConsumer {
        public:
            void on_error(const lfs::ErrorNotification& notification,
                          const lfs::ErrorDeliveryInfo&) noexcept override {
                ++count;
                surface = notification.surface;
            }
            int count = 0;
            lfs::ErrorSurface surface = lfs::ErrorSurface::StatusOnly;
        } consumer;
        auto subscription = lfs::ErrorBus::instance().subscribe(consumer);
        screen::ScreenService screens;
        RenderingManager manager(screens);
        auto restored = manager.getSettings();
        restored.environment_mode = EnvironmentBackgroundMode::Equirectangular;
        restored.environment_map_path = "missing_saved_environment.hdr";
        restored.environment_exposure = 1.25f;

        // This mirrors the VIEW chapter restore path. It must keep accepting the
        // saved settings while reporting a missing custom map to the user.
        manager.restoreSettingsFromProject(restored);

        EXPECT_EQ(consumer.count, 1);
        EXPECT_EQ(consumer.surface, lfs::ErrorSurface::Toast);
        EXPECT_EQ(manager.getSettings().environment_mode, restored.environment_mode);
        EXPECT_EQ(manager.getSettings().environment_map_path, restored.environment_map_path);
        EXPECT_FLOAT_EQ(manager.getSettings().environment_exposure, restored.environment_exposure);

        restored.environment_map_path = lfs::core::path_to_utf8(environment_path_);
        manager.restoreSettingsFromProject(restored);
        EXPECT_EQ(consumer.count, 1);
        EXPECT_EQ(manager.getSettings().environment_map_path, restored.environment_map_path);
    }

    TEST_F(InputControllerDatasetLoadTest, SingleDroppedVideoRequestsActionChoice) {
        expectNoImmediateVideoAction();
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};

        std::optional<std::filesystem::path> requested_video_path;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto& e) {
            requested_video_path = e.path;
        });

        const auto drop_path = std::filesystem::temp_directory_path() / "drag_drop_video.mp4";
        controller.handleFileDrop({lfs::core::path_to_utf8(drop_path)});

        ASSERT_TRUE(requested_video_path.has_value());
        EXPECT_EQ(*requested_video_path, drop_path);
    }

    TEST_F(InputControllerDatasetLoadTest, SingleDroppedVideoExtensionIsCaseInsensitive) {
        expectNoImmediateVideoAction();
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};

        std::optional<std::filesystem::path> requested_video_path;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto& e) {
            requested_video_path = e.path;
        });

        const auto drop_path = std::filesystem::temp_directory_path() / "drag_drop_video.MP4";
        controller.handleFileDrop({lfs::core::path_to_utf8(drop_path)});

        ASSERT_TRUE(requested_video_path.has_value());
        EXPECT_EQ(*requested_video_path, drop_path);
    }

    TEST_F(InputControllerDatasetLoadTest, DroppedMovRequestsActionChoiceLikeMp4) {
        expectNoImmediateVideoAction();
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::vector<core::events::cmd::ChooseVideoDropAction> choices;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto& e) { choices.push_back(e); });
        core::events::state::FileDropFailed::when([](const auto& e) { ADD_FAILURE() << e.error; });

        for (const char* const name : {"drag_drop_iphone.mov", "IMG_0001.MOV"}) {
            SCOPED_TRACE(name);
            choices.clear();
            const auto drop_path = std::filesystem::temp_directory_path() / name;
            controller.handleFileDrop({lfs::core::path_to_utf8(drop_path)});
            ASSERT_EQ(choices.size(), 1u);
            EXPECT_EQ(choices.front().path, drop_path);
            EXPECT_TRUE(choices.front().paths.empty());
        }
    }

    TEST_F(InputControllerDatasetLoadTest, DroppedFolderOfMovRequestsActionChoice) {
        expectNoImmediateVideoAction();
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        const lfs::test::licht::TemporaryDirectory temporary{"drop-mov-folder"};
        std::ofstream(temporary.path / "clip_10.mov").put('\0');
        std::ofstream(temporary.path / "clip_2.MOV").put('\0');
        std::vector<core::events::cmd::ChooseVideoDropAction> choices;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto& e) { choices.push_back(e); });

        controller.handleFileDrop({lfs::core::path_to_utf8(temporary.path)});

        ASSERT_EQ(choices.size(), 1u);
        EXPECT_EQ(choices.front().path, temporary.path / "clip_2.MOV");
        EXPECT_EQ(choices.front().paths,
                  (std::vector<std::filesystem::path>{temporary.path / "clip_2.MOV", temporary.path / "clip_10.mov"}));
    }

    TEST_F(InputControllerDatasetLoadTest, VideoDropGoesToCaptureOnlyWhileItsTabIsSelected) {
        const lfs::test::licht::TemporaryDirectory temporary{"drop-capture-active"};
        ViewerOptions options;
        options.show_startup_overlay = false;
        options.project_lifecycle_settings_path = temporary.path / "lifecycle.json";
        VisualizerImpl viewer(options);
        // Only the drop itself is under test; the real handlers would start Python.
        lfs::event::EventBridge::instance().clear_all();
        auto* const gui = services().guiOrNull();
        ASSERT_NE(gui, nullptr);

        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::vector<core::events::cmd::ChooseVideoDropAction> choices;
        std::vector<core::events::cmd::OpenSlamCapture> opens;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto& e) { choices.push_back(e); });
        core::events::cmd::OpenSlamCapture::when([&](const auto& e) { opens.push_back(e); });

        const auto clips = temporary.path / "clips";
        std::filesystem::create_directories(clips);
        const auto first = clips / "clip_1.mov";
        const auto second = clips / "clip_2.MOV";
        std::ofstream(first).put('\0');
        std::ofstream(second).put('\0');
        const std::vector<std::filesystem::path> both{first, second};
        const std::vector<std::vector<std::string>> drops{
            {lfs::core::path_to_utf8(first)},
            {lfs::core::path_to_utf8(second)},
            {lfs::core::path_to_utf8(first), lfs::core::path_to_utf8(second)},
            {lfs::core::path_to_utf8(clips)},
        };

        gui->screenHost().properties().setActiveTab("lfs.capture_rail");
        for (const auto& drop : drops)
            controller.handleFileDrop(drop);
        EXPECT_TRUE(choices.empty());
        ASSERT_EQ(opens.size(), 4u);
        EXPECT_EQ(opens[0].path, first);
        EXPECT_EQ(opens[1].path, second);
        EXPECT_EQ(opens[2].paths, both);
        EXPECT_EQ(opens[3].paths, both);

        opens.clear();
        for (const char* const tab : {"lfs.rendering", "lfs.training", ""}) {
            SCOPED_TRACE(tab);
            choices.clear();
            gui->screenHost().properties().setActiveTab(tab);
            for (const auto& drop : drops)
                controller.handleFileDrop(drop);
            EXPECT_TRUE(opens.empty());
            EXPECT_EQ(choices.size(), 4u);
        }
    }

    TEST_F(InputControllerDatasetLoadTest, VideoDropChoiceLeadsWithCaptureUnlessLegacyWindowsAreUsed) {
        const auto labels = [](const gui::VideoDropChoice& choice) {
            std::vector<std::string> result;
            for (const auto& button : choice.buttons)
                result.push_back(button.label);
            return result;
        };

        const auto capture = gui::makeVideoDropChoice(false);
        EXPECT_EQ(labels(capture), (std::vector<std::string>{"Capture", "Extract Frames from Video", "Cancel"}));
        EXPECT_EQ(capture.capture_label, "Capture");
        const auto legacy = gui::makeVideoDropChoice(true);
        EXPECT_EQ(labels(legacy), (std::vector<std::string>{"Extract Frames from Video", "Camera Tracking", "Cancel"}));
        EXPECT_EQ(legacy.capture_label, "Camera Tracking");
        for (const auto& choice : {capture, legacy}) {
            EXPECT_EQ(choice.buttons[0].style, "primary");
            EXPECT_EQ(choice.buttons[1].style, "secondary");
            EXPECT_EQ(choice.buttons[2].style, "secondary");
        }
    }

    TEST_F(InputControllerDatasetLoadTest, VideoMixedWithOtherDropDoesNotRequestActionChoice) {
        expectNoImmediateVideoAction();
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        services().set(&rendering_manager);

        bool video_import_requested = false;
        std::optional<core::events::state::FileDropFailed> failure;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto&) {
            video_import_requested = true;
        });
        core::events::state::FileDropFailed::when([&](const auto& e) { failure = e; });

        const auto video_path = std::filesystem::temp_directory_path() / "drag_drop_video.mp4";
        const auto hdr_path = std::filesystem::temp_directory_path() / "drag_drop_environment.hdr";
        controller.handleFileDrop({
            lfs::core::path_to_utf8(video_path),
            lfs::core::path_to_utf8(hdr_path),
        });

        EXPECT_FALSE(video_import_requested);
        ASSERT_TRUE(failure.has_value());
        EXPECT_EQ(failure->files, std::vector<std::string>{lfs::core::path_to_utf8(video_path)});
        EXPECT_NE(failure->error.find("separately"), std::string::npos);
        const auto settings = rendering_manager.getSettings();
        EXPECT_EQ(settings.environment_mode, EnvironmentBackgroundMode::Equirectangular);
        EXPECT_EQ(lfs::core::utf8_to_path(settings.environment_map_path), hdr_path);
    }

    TEST_F(InputControllerDatasetLoadTest, MixedDropReportsEverySkippedItem) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::vector<core::events::cmd::LoadFile> loads;
        std::optional<core::events::state::FileDropFailed> failure;
        core::events::cmd::LoadFile::when([&](const auto& e) { loads.push_back(e); });
        core::events::state::FileDropFailed::when([&](const auto& e) { failure = e; });

        const auto splat = std::filesystem::temp_directory_path() / "drop_splat.ply";
        const auto video = std::filesystem::temp_directory_path() / "drop_video.mp4";
        const auto project = std::filesystem::temp_directory_path() / "drop_project.licht";
        const auto unknown = std::filesystem::temp_directory_path() / "drop_unknown.xyz";
        controller.handleFileDrop({lfs::core::path_to_utf8(video), lfs::core::path_to_utf8(splat),
                                   lfs::core::path_to_utf8(project), lfs::core::path_to_utf8(unknown)});

        ASSERT_EQ(loads.size(), 1u);
        EXPECT_EQ(loads.front().paths, std::vector<std::filesystem::path>{splat});
        ASSERT_TRUE(failure.has_value());
        EXPECT_EQ(failure->files,
                  (std::vector<std::string>{lfs::core::path_to_utf8(video), lfs::core::path_to_utf8(project),
                                            lfs::core::path_to_utf8(unknown)}));
        EXPECT_NE(failure->error.find("separately"), std::string::npos);
        EXPECT_NE(failure->error.find("Supported formats"), std::string::npos);
    }

    TEST_F(InputControllerDatasetLoadTest, TwoVideosRequestActionChoice) {
        expectNoImmediateVideoAction();
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::vector<core::events::cmd::ChooseVideoDropAction> choices;
        std::optional<core::events::state::FileDropFailed> failure;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto& e) { choices.push_back(e); });
        core::events::state::FileDropFailed::when([&](const auto& e) { failure = e; });
        const auto first = std::filesystem::temp_directory_path() / "drop_first.mp4";
        const auto second = std::filesystem::temp_directory_path() / "drop_second.MOV";
        controller.handleFileDrop({lfs::core::path_to_utf8(second), lfs::core::path_to_utf8(first)});
        EXPECT_FALSE(failure.has_value());
        ASSERT_EQ(choices.size(), 1u);
        EXPECT_EQ(choices.front().path, first);
        EXPECT_EQ(choices.front().paths, (std::vector<std::filesystem::path>{first, second}));
    }

    TEST_F(InputControllerDatasetLoadTest, MultipleInsvVideosOpenSlamCaptureDirectly) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::vector<core::events::cmd::OpenSlamCapture> opened;
        bool choice_requested = false;
        core::events::cmd::OpenSlamCapture::when([&](const auto& e) { opened.push_back(e); });
        core::events::cmd::ChooseVideoDropAction::when([&](const auto&) { choice_requested = true; });
        const auto first = std::filesystem::temp_directory_path() / "rig_0.insv";
        const auto second = std::filesystem::temp_directory_path() / "rig_1.insv";
        controller.handleFileDrop({lfs::core::path_to_utf8(second), lfs::core::path_to_utf8(first)});
        EXPECT_FALSE(choice_requested);
        ASSERT_EQ(opened.size(), 1u);
        EXPECT_EQ(opened.front().path, first);
        EXPECT_EQ(opened.front().paths, (std::vector<std::filesystem::path>{first, second}));
    }

    TEST_F(InputControllerDatasetLoadTest, MixedMultiCameraDropAndSingleCalibrationJsonOpenSlamCapture) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        const auto base = std::filesystem::temp_directory_path() / "lfs_drop_mixed_rig_test";
        std::error_code ec;
        std::filesystem::remove_all(base, ec);
        std::filesystem::create_directories(base);

        const auto v0 = base / "cam0.mp4";
        const auto v1 = base / "cam1.mp4";
        const auto calib = base / "rig_calib.json";
        const auto mask = base / "cam0_mask.png";
        std::ofstream(v0).put('\0');
        std::ofstream(v1).put('\0');
        std::ofstream(mask).put('\0');
        {
            std::ofstream cf(calib);
            cf << R"({"rig_type":"multi_camera","cameras":[{"width":640,"height":480,"fx":500,"fy":500}]})";
        }

        std::vector<core::events::cmd::OpenSlamCapture> opened;
        std::vector<core::events::cmd::LoadConfigFile> configs;
        core::events::cmd::OpenSlamCapture::when([&](const auto& e) { opened.push_back(e); });
        core::events::cmd::LoadConfigFile::when([&](const auto& e) { configs.push_back(e); });

        controller.handleFileDrop({
            lfs::core::path_to_utf8(v1),
            lfs::core::path_to_utf8(calib),
            lfs::core::path_to_utf8(mask),
            lfs::core::path_to_utf8(v0),
        });
        ASSERT_EQ(opened.size(), 1u);
        EXPECT_EQ(opened.front().paths, (std::vector<std::filesystem::path>{v0, v1}));
        EXPECT_EQ(opened.front().calibration_path, calib);
        EXPECT_EQ(opened.front().mask_paths, (std::vector<std::filesystem::path>{mask}));
        EXPECT_TRUE(configs.empty());

        opened.clear();
        controller.handleFileDrop({lfs::core::path_to_utf8(calib)});
        ASSERT_EQ(opened.size(), 1u);
        EXPECT_EQ(opened.front().calibration_path, calib);
        EXPECT_TRUE(configs.empty());

        std::filesystem::remove_all(base, ec);
    }

    TEST_F(InputControllerDatasetLoadTest, UnknownAlongsideSplatIsReported) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::optional<core::events::state::FileDropFailed> failure;
        core::events::state::FileDropFailed::when([&](const auto& e) { failure = e; });
        const auto splat = std::filesystem::temp_directory_path() / "drop_splat.ply";
        const auto unknown = std::filesystem::temp_directory_path() / "drop_unknown.xyz";
        controller.handleFileDrop({lfs::core::path_to_utf8(splat), lfs::core::path_to_utf8(unknown)});
        ASSERT_TRUE(failure.has_value());
        EXPECT_EQ(failure->files, std::vector<std::string>{lfs::core::path_to_utf8(unknown)});
        EXPECT_NE(failure->error.find("Supported formats"), std::string::npos);
    }

    TEST_F(InputControllerDatasetLoadTest, UnknownDropLocalizesWholeSupportedFormatsDetail) {
        auto& locale = lfs::event::LocalizationManager::getInstance();
        locale.setOverride("file_drop.supported_formats_detail", "Valid inputs: {} plus dataset folders");

        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::optional<core::events::state::FileDropFailed> failure;
        core::events::state::FileDropFailed::when([&](const auto& e) { failure = e; });
        controller.handleFileDrop({"drop_unknown.xyz"});

        locale.clearOverride("file_drop.supported_formats_detail");
        ASSERT_TRUE(failure.has_value());
        EXPECT_NE(failure->error.find("Valid inputs:"), std::string::npos);
        EXPECT_NE(failure->error.find(".mp4"), std::string::npos);
        EXPECT_EQ(failure->error.find("Supported formats:"), std::string::npos);
    }

    TEST_F(InputControllerDatasetLoadTest, MixedFileDropEmitsOneOrderedBatch) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);
        std::vector<core::events::cmd::LoadFile> commands;
        core::events::cmd::LoadFile::when([&](const auto& command) { commands.push_back(command); });
        const std::vector<std::string> paths{
            "third.ply", "first.sog", "second.spz", "mesh.obj",
            "fourth.ply", "fifth.sog", "sixth.spz", "last.ply"};
        for (size_t count = 2; count <= paths.size(); ++count) {
            commands.clear();
            controller.handleFileDrop({paths.begin(), paths.begin() + count});
            ASSERT_EQ(commands.size(), 1u);
            ASSERT_EQ(commands[0].paths.size(), count);
            EXPECT_TRUE(commands[0].user_batch);
            EXPECT_EQ(commands[0].path, core::utf8_to_path(paths.front()));
            for (size_t index = 0; index < count; ++index)
                EXPECT_EQ(commands[0].paths[index], core::utf8_to_path(paths[index]));
        }
    }

    TEST_F(InputControllerDatasetLoadTest, SingleDroppedPlyStillUsesSplatLoader) {
        expectNoImmediateVideoAction();
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};

        std::optional<core::events::cmd::LoadFile> load_file;
        bool video_import_requested = false;
        core::events::cmd::LoadFile::when([&](const auto& e) {
            load_file = e;
        });
        core::events::cmd::ChooseVideoDropAction::when([&](const auto&) {
            video_import_requested = true;
        });

        const auto drop_path = std::filesystem::temp_directory_path() / "drag_drop_splat.ply";
        controller.handleFileDrop({lfs::core::path_to_utf8(drop_path)});

        ASSERT_TRUE(load_file.has_value());
        EXPECT_EQ(load_file->path, drop_path);
        EXPECT_FALSE(load_file->is_dataset);
        EXPECT_TRUE(load_file->user_batch);
        EXPECT_FALSE(video_import_requested);
    }

    TEST_F(InputControllerDatasetLoadTest, UnrecognizedSingleDropStillReportsFailure) {
        Viewport viewport(200, 200);
        lfs::vis::TestViewTargets controller_views{viewport};
        InputController controller{nullptr, controller_views};

        std::optional<core::events::state::FileDropFailed> failure;
        core::events::state::FileDropFailed::when([&](const auto& e) {
            failure = e;
        });

        const auto drop_path = std::filesystem::temp_directory_path() / "drag_drop_unknown.not_video";
        controller.handleFileDrop({lfs::core::path_to_utf8(drop_path)});

        ASSERT_TRUE(failure.has_value());
        ASSERT_EQ(failure->files.size(), 1u);
        EXPECT_EQ(failure->files.front(), lfs::core::path_to_utf8(drop_path));
        EXPECT_NE(failure->error.find(".mp4"), std::string::npos);
    }

    TEST_F(InputControllerDatasetLoadTest, SingleDroppedMcapInsvOsvOpensSlamCapture) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);

        for (const char* name : {"scan.mcap", "rig.insv", "osmo.osv"}) {
            std::optional<std::filesystem::path> opened;
            core::events::cmd::OpenSlamCapture::when([&](const auto& e) { opened = e.path; });

            const auto drop_path = std::filesystem::temp_directory_path() / name;
            controller.handleFileDrop({lfs::core::path_to_utf8(drop_path)});

            ASSERT_TRUE(opened.has_value()) << name;
            EXPECT_EQ(*opened, drop_path) << name;
        }
    }

    TEST_F(InputControllerDatasetLoadTest, DroppedSlamCaptureFoldersOpenSlamWithoutHijackingDatasets) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);

        const auto base = std::filesystem::temp_directory_path() / "lfs_drop_slam_folders_test";
        std::error_code ec;
        std::filesystem::remove_all(base, ec);

        // 1. Tersus MCAP folder -> OpenSlamCapture
        const auto tersus_dir = base / "tersus_capture";
        std::filesystem::create_directories(tersus_dir / "data");
        std::ofstream(tersus_dir / "data" / "recording.mcap").put('\0');

        std::optional<std::filesystem::path> opened;
        core::events::cmd::OpenSlamCapture::when([&](const auto& e) { opened = e.path; });
        controller.handleFileDrop({lfs::core::path_to_utf8(tersus_dir)});
        ASSERT_TRUE(opened.has_value());
        EXPECT_EQ(*opened, tersus_dir);

        // 2. Raw image sequence folder (no COLMAP/transforms) -> OpenSlamCapture
        const auto seq_dir = base / "raw_photos";
        std::filesystem::create_directories(seq_dir);
        std::ofstream(seq_dir / "0001.jpg").put('\0');
        std::ofstream(seq_dir / "0002.jpg").put('\0');

        opened.reset();
        controller.handleFileDrop({lfs::core::path_to_utf8(seq_dir)});
        ASSERT_TRUE(opened.has_value());
        EXPECT_EQ(*opened, seq_dir);

        std::filesystem::remove_all(base, ec);
    }

    TEST_F(InputControllerDatasetLoadTest, DroppedPlainVideoFoldersOfferChoiceAndRespectSlamPanel) {
        Viewport viewport(200, 200);
        TestViewTargets controller_views{viewport};
        InputController controller(nullptr, controller_views);

        const auto base = std::filesystem::temp_directory_path() / "lfs_drop_plain_video_folders_test";
        std::error_code ec;
        std::filesystem::remove_all(base, ec);

        struct Cleanup {
            std::filesystem::path dir;
            ~Cleanup() {
                std::error_code rm_ec;
                std::filesystem::remove_all(dir, rm_ec);
            }
        } cleanup{base};

        // 1. Folder with 2 plain videos -> ChooseVideoDropAction with naturally sorted paths.
        const auto multi_dir = base / "multi_clips";
        std::filesystem::create_directories(multi_dir);
        std::ofstream(multi_dir / "clip_10.MOV").put('\0');
        std::ofstream(multi_dir / "clip_2.mp4").put('\0');

        std::vector<core::events::cmd::ChooseVideoDropAction> choices;
        std::vector<core::events::cmd::OpenSlamCapture> opens;
        core::events::cmd::ChooseVideoDropAction::when([&](const auto& e) { choices.push_back(e); });
        core::events::cmd::OpenSlamCapture::when([&](const auto& e) { opens.push_back(e); });

        controller.handleFileDrop({lfs::core::path_to_utf8(multi_dir)});
        ASSERT_EQ(choices.size(), 1u);
        EXPECT_TRUE(opens.empty());
        EXPECT_EQ(choices.front().path, multi_dir / "clip_2.mp4");
        EXPECT_EQ(choices.front().paths,
                  (std::vector<std::filesystem::path>{multi_dir / "clip_2.mp4", multi_dir / "clip_10.MOV"}));

        // 2. Folder with a single plain video -> ChooseVideoDropAction with single primary path.
        const auto single_dir = base / "single_clip";
        std::filesystem::create_directories(single_dir);
        std::ofstream(single_dir / "solo.mp4").put('\0');

        choices.clear();
        controller.handleFileDrop({lfs::core::path_to_utf8(single_dir)});
        ASSERT_EQ(choices.size(), 1u);
        EXPECT_TRUE(opens.empty());
        EXPECT_EQ(choices.front().path, single_dir / "solo.mp4");
        EXPECT_TRUE(choices.front().paths.empty());

        // 3. Multi-item drop combining two plain-video folders -> ChooseVideoDropAction with merged videos.
        choices.clear();
        controller.handleFileDrop({lfs::core::path_to_utf8(multi_dir), lfs::core::path_to_utf8(single_dir)});
        ASSERT_EQ(choices.size(), 1u);
        EXPECT_TRUE(opens.empty());
        EXPECT_EQ(choices.front().paths.size(), 3u);

        // 4. Folder named like a video file (e.g. take1.mp4/) -> routed as folder, not raw file.
        const auto mp4_named_dir = base / "take1.mp4";
        std::filesystem::create_directories(mp4_named_dir);
        std::ofstream(mp4_named_dir / "inner_a.mp4").put('\0');
        std::ofstream(mp4_named_dir / "inner_b.mp4").put('\0');

        choices.clear();
        controller.handleFileDrop({lfs::core::path_to_utf8(mp4_named_dir)});
        ASSERT_EQ(choices.size(), 1u);
        EXPECT_EQ(choices.front().path, mp4_named_dir / "inner_a.mp4");
        EXPECT_EQ(choices.front().paths.size(), 2u);

        // 5. Folder with rig .insv files or calibration JSON -> OpenSlamCapture directly.
        const auto rig_dir = base / "rig_clips";
        std::filesystem::create_directories(rig_dir);
        std::ofstream(rig_dir / "VID_01.insv").put('\0');
        std::ofstream(rig_dir / "proxy.mp4").put('\0');

        choices.clear();
        opens.clear();
        controller.handleFileDrop({lfs::core::path_to_utf8(rig_dir)});
        EXPECT_TRUE(choices.empty());
        ASSERT_EQ(opens.size(), 1u);
        EXPECT_EQ(opens.front().path, rig_dir / "VID_01.insv");

        const auto cal_dir = base / "cal_clips";
        std::filesystem::create_directories(cal_dir);
        std::ofstream(cal_dir / "clip_1.mp4").put('\0');
        std::ofstream(cal_dir / "clip_2.mp4").put('\0');
        std::ofstream(cal_dir / "rig.json") << R"({"projection_model":"OPENCV","width":1920,"height":1080,"fx":1000})";

        choices.clear();
        opens.clear();
        controller.handleFileDrop({lfs::core::path_to_utf8(cal_dir)});
        EXPECT_TRUE(choices.empty());
        ASSERT_EQ(opens.size(), 1u);
        EXPECT_EQ(opens.front().calibration_path, cal_dir / "rig.json");

        // 6. Mixed drop (plain-video folder + splat) -> loads splat, reports skipped folder, no choice modal.
        const auto splat_file = base / "model.ply";
        std::ofstream(splat_file) << "ply\n";
        std::vector<core::events::cmd::LoadFile> loads;
        std::optional<core::events::state::FileDropFailed> failure;
        core::events::cmd::LoadFile::when([&](const auto& e) { loads.push_back(e); });
        core::events::state::FileDropFailed::when([&](const auto& e) { failure = e; });

        choices.clear();
        opens.clear();
        controller.handleFileDrop({lfs::core::path_to_utf8(multi_dir), lfs::core::path_to_utf8(splat_file)});
        EXPECT_TRUE(choices.empty());
        EXPECT_TRUE(opens.empty());
        ASSERT_EQ(loads.size(), 1u);
        EXPECT_EQ(loads.front().paths, std::vector<std::filesystem::path>{splat_file});
        ASSERT_TRUE(failure.has_value());
        EXPECT_EQ(failure->files, std::vector<std::string>{lfs::core::path_to_utf8(multi_dir)});
    }

} // namespace lfs::vis
