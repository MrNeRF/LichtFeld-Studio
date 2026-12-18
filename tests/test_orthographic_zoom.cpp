/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/crop_polygon.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/point_cloud.hpp"
#include "core/services.hpp"
#include "gui/gui_focus_state.hpp"
#include "gui/gui_manager.hpp"
#include "input/input_controller.hpp"
#include "input/input_router.hpp"
#include "input/key_codes.hpp"
#include "licht_test_support.hpp"
#include "rendering/render_pass.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "visualizer/gui_capabilities.hpp"
#include "visualizer/visualizer_impl.hpp"
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <optional>
#include <string>

namespace lfs::vis {
    class OrthographicZoomTest : public ::testing::Test {
    protected:
        void SetUp() override {
            if (const auto* previous = std::getenv("LFS_HOME"))
                previous_home_ = previous;
            setHome(temporary_.path.string());
            previous_persistence_enabled_ = input::InputBindings::isPersistenceEnabled();
            input::InputBindings::setPersistenceEnabled(false);
            services().clear();
            gui::guiFocusState().reset();
            lfs::event::EventBridge::instance().clear_all();
        }

        void TearDown() override {
            services().clear();
            gui::guiFocusState().reset();
            lfs::event::EventBridge::instance().clear_all();
            input::InputBindings::setPersistenceEnabled(previous_persistence_enabled_);
            setHome(previous_home_);
        }

        static void setHome(const std::optional<std::string>& value) {
#ifdef _WIN32
            (void)_putenv_s("LFS_HOME", value ? value->c_str() : "");
#else
            if (value)
                (void)setenv("LFS_HOME", value->c_str(), 1);
            else
                (void)unsetenv("LFS_HOME");
#endif
        }

        static void configure(RenderingManager& rendering) {
            services().set(&rendering);
            auto settings = rendering.getSettings();
            settings.orthographic = true;
            settings.ortho_scale = 70.0f;
            rendering.updateSettings(settings);
        }

        static float renderedScale(const Viewport& viewport, const RenderingManager& rendering) {
            FrameContext context{.viewport = viewport,
                                 .settings = rendering.getSettings(),
                                 .render_size = viewport.windowSize};
            return context.makeFrameView().ortho_scale;
        }

        ViewerOptions projectOptions() const {
            ViewerOptions options;
            options.show_startup_overlay = false;
            options.project_lifecycle_settings_path = temporary_.path / "lifecycle.json";
            return options;
        }

        static VulkanViewportPassParams overlays(VisualizerImpl& viewer) {
            auto* gui = viewer.getGuiManager();
            gui->viewport_layout_.pos = {0.0f, 0.0f};
            gui->viewport_layout_.size = {400.0f, 200.0f};
            return gui->buildVulkanViewportParams({400, 200}, 0);
        }

        lfs::test::licht::TemporaryDirectory temporary_{"lfs-orthographic-zoom"};
        std::optional<std::string> previous_home_;
        bool previous_persistence_enabled_ = true;
    };

    TEST_F(OrthographicZoomTest, WheelZoomsSceneWithRestoredOverrideWithoutMovingCamera) {
        Viewport viewport(200, 200);
        viewport.ortho_scale_override = 100.0f;
        InputController controller(nullptr, viewport);
        RenderingManager rendering;
        configure(rendering);
        const auto eye = viewport.camera.t;
        const auto pivot = viewport.camera.pivot;

        controller.handleScroll(0.0, 1.0);
        EXPECT_NEAR(renderedScale(viewport, rendering), 110.0f, 1e-4f);
        EXPECT_NEAR(rendering.getSettings().ortho_scale, 110.0f, 1e-4f);
        // A step out undoes a step in: the zoom is exponential.
        controller.handleScroll(0.0, -1.0);
        EXPECT_NEAR(renderedScale(viewport, rendering), 100.0f, 1e-4f);
        EXPECT_NEAR(rendering.getSettings().ortho_scale, 100.0f, 1e-4f);
        EXPECT_EQ(viewport.camera.t, eye);
        EXPECT_EQ(viewport.camera.pivot, pivot);
    }

    TEST_F(OrthographicZoomTest, WheelZoomIsReversibleAtEveryZoomSpeed) {
        for (const float zoom_speed : {1.0f, 11.0f, 50.0f, 100.0f}) {
            SCOPED_TRACE(zoom_speed);
            Viewport viewport(200, 200);
            viewport.camera.setZoomSpeed(zoom_speed);
            InputController controller(nullptr, viewport);
            RenderingManager rendering;
            configure(rendering);
            for (const double steps : {1.0, 3.0, -2.0}) {
                controller.handleScroll(0.0, steps);
                const float zoomed = renderedScale(viewport, rendering);
                EXPECT_EQ(zoomed > 70.0f, steps > 0.0);
                controller.handleScroll(0.0, -steps);
                EXPECT_NEAR(renderedScale(viewport, rendering), 70.0f, 1e-3f) << steps;
            }
            services().clear();
        }
    }

    TEST_F(OrthographicZoomTest, WheelUsesGlobalScaleWithoutCreatingPrimaryOverride) {
        Viewport viewport(200, 200);
        InputController controller(nullptr, viewport);
        RenderingManager rendering;
        configure(rendering);
        controller.handleScroll(0.0, 1.0);
        EXPECT_NEAR(renderedScale(viewport, rendering), 77.0f, 1e-4f);
        EXPECT_FALSE(viewport.ortho_scale_override);
    }

    TEST_F(OrthographicZoomTest, WheelKeepsRestoredScaleWithinLimits) {
        Viewport viewport(200, 200);
        InputController controller(nullptr, viewport);
        RenderingManager rendering;
        configure(rendering);
        viewport.ortho_scale_override = 10000.0f;
        controller.handleScroll(0.0, 1.0);
        EXPECT_FLOAT_EQ(renderedScale(viewport, rendering), 10000.0f);
        viewport.ortho_scale_override = 1.0f;
        controller.handleScroll(0.0, -1.0);
        EXPECT_FLOAT_EQ(renderedScale(viewport, rendering), 1.0f);
    }

    TEST_F(OrthographicZoomTest, HomeKeyRestoresOrthographicScaleForHomePose) {
        Viewport viewport(200, 200);
        InputController controller(nullptr, viewport);
        input::InputRouter router;
        router.setInputController(&controller);
        router.focusViewportKeyboard();
        controller.setInputRouter(&router);
        controller.initialize();
        RenderingManager rendering;
        configure(rendering);
        auto settings = rendering.getSettings();
        settings.ortho_scale = 2.14f;
        rendering.updateSettings(settings);
        viewport.camera.t = glm::vec3(0.0f, 0.0f, 10.0f);
        viewport.camera.pivot = glm::vec3(0.0f);
        viewport.camera.R = glm::mat3(1.0f);
        viewport.camera.saveHomePosition();
        viewport.camera.t = glm::vec3(1.0f, 2.0f, 3.0f);
        viewport.camera.pivot = glm::vec3(2.0f);

        controller.handleKey(input::KEY_H, input::ACTION_PRESS, input::KEYMOD_NONE);

        const float vfov = lfs::rendering::focalLengthToVFov(settings.focal_length_mm);
        const float expected_scale = viewport.windowSize.y /
                                     (2.0f * glm::length(viewport.camera.home_pivot - viewport.camera.home_t) *
                                      std::tan(glm::radians(vfov) * 0.5f));
        EXPECT_FLOAT_EQ(renderedScale(viewport, rendering), expected_scale);
        EXPECT_EQ(viewport.camera.t, viewport.camera.home_t);
        EXPECT_EQ(viewport.camera.pivot, viewport.camera.home_pivot);
    }

    // A home saved in orthographic projection carries its framing: wheel zoom leaves the
    // pose untouched, so the pose alone cannot restore it.
    TEST_F(OrthographicZoomTest, HomeKeyRestoresTheFramingSavedWithTheHome) {
        Viewport viewport(200, 200);
        InputController controller(nullptr, viewport);
        input::InputRouter router;
        router.setInputController(&controller);
        router.focusViewportKeyboard();
        controller.setInputRouter(&router);
        controller.initialize();
        RenderingManager rendering;
        configure(rendering);
        viewport.camera.t = glm::vec3(0.0f, 0.0f, 10.0f);
        viewport.camera.pivot = glm::vec3(0.0f);
        viewport.camera.R = glm::mat3(1.0f);
        // 4 world units tall in a 200 px viewport: 50 px per world unit.
        viewport.camera.saveHomePosition(4.0f);

        controller.handleScroll(0.0, 5.0);
        ASSERT_GT(renderedScale(viewport, rendering), 70.0f);
        EXPECT_EQ(viewport.camera.t, viewport.camera.home_t);

        controller.handleKey(input::KEY_H, input::ACTION_PRESS, input::KEYMOD_NONE);

        EXPECT_FLOAT_EQ(renderedScale(viewport, rendering), 50.0f);
        EXPECT_FLOAT_EQ(rendering.getSettings().ortho_scale, 50.0f);
        EXPECT_EQ(viewport.camera.t, viewport.camera.home_t);
        EXPECT_EQ(viewport.camera.pivot, viewport.camera.home_pivot);
    }

    TEST_F(OrthographicZoomTest, ResetCameraCommandRestoresOrthographicScale) {
        Viewport viewport(200, 200);
        InputController controller(nullptr, viewport);
        RenderingManager rendering;
        configure(rendering);
        auto settings = rendering.getSettings();
        settings.ortho_scale = 2.14f;
        rendering.updateSettings(settings);
        viewport.camera.t = glm::vec3(0.0f, 0.0f, 10.0f);
        viewport.camera.pivot = glm::vec3(0.0f);
        viewport.camera.R = glm::mat3(1.0f);
        viewport.camera.saveHomePosition();

        lfs::core::events::cmd::ResetCamera{}.emit();

        const float vfov = lfs::rendering::focalLengthToVFov(settings.focal_length_mm);
        const float expected_scale = viewport.windowSize.y /
                                     (2.0f * glm::length(viewport.camera.home_pivot - viewport.camera.home_t) *
                                      std::tan(glm::radians(vfov) * 0.5f));
        EXPECT_FLOAT_EQ(renderedScale(viewport, rendering), expected_scale);
    }

    TEST_F(OrthographicZoomTest, HomeKeyUpdatesRestoredPrimaryScaleOverride) {
        Viewport viewport(200, 200);
        InputController controller(nullptr, viewport);
        input::InputRouter router;
        router.setInputController(&controller);
        router.focusViewportKeyboard();
        controller.setInputRouter(&router);
        controller.initialize();
        RenderingManager rendering;
        configure(rendering);
        viewport.ortho_scale_override = 2.14f;
        viewport.camera.t = glm::vec3(0.0f, 0.0f, 10.0f);
        viewport.camera.pivot = glm::vec3(0.0f);
        viewport.camera.R = glm::mat3(1.0f);
        viewport.camera.saveHomePosition();

        controller.handleKey(input::KEY_H, input::ACTION_PRESS, input::KEYMOD_NONE);

        const float vfov = lfs::rendering::focalLengthToVFov(rendering.getSettings().focal_length_mm);
        const float expected_scale = viewport.windowSize.y /
                                     (2.0f * glm::length(viewport.camera.home_pivot - viewport.camera.home_t) *
                                      std::tan(glm::radians(vfov) * 0.5f));
        ASSERT_TRUE(viewport.ortho_scale_override.has_value());
        EXPECT_FLOAT_EQ(*viewport.ortho_scale_override, expected_scale);
        EXPECT_FLOAT_EQ(rendering.getSettings().ortho_scale, expected_scale);
    }

    TEST_F(OrthographicZoomTest, HomeKeyRestoresOnlyTheFocusedSplitViewportScale) {
        Viewport viewport(400, 200);
        InputController controller(nullptr, viewport);
        input::InputRouter router;
        router.setInputController(&controller);
        router.focusViewportKeyboard();
        controller.setInputRouter(&router);
        controller.initialize();
        RenderingManager rendering;
        configure(rendering);
        rendering.restoreSplitViewMode(SplitViewMode::IndependentDual, viewport);
        auto& secondary = rendering.resolvePanelViewport(viewport, SplitViewPanelId::Right);
        secondary.windowSize = {200, 200};
        secondary.camera.t = glm::vec3(0.0f, 0.0f, 10.0f);
        secondary.camera.pivot = glm::vec3(0.0f);
        secondary.camera.R = glm::mat3(1.0f);
        secondary.camera.saveHomePosition();
        secondary.ortho_scale_override = 2.14f;
        controller.setFocusedSplitPanel(SplitViewPanelId::Right);

        controller.handleKey(input::KEY_H, input::ACTION_PRESS, input::KEYMOD_NONE);

        const float vfov = lfs::rendering::focalLengthToVFov(rendering.getSettings().focal_length_mm);
        const float expected_scale = secondary.windowSize.y /
                                     (2.0f * glm::length(secondary.camera.home_pivot - secondary.camera.home_t) *
                                      std::tan(glm::radians(vfov) * 0.5f));
        EXPECT_FLOAT_EQ(renderedScale(secondary, rendering), expected_scale);
        EXPECT_FLOAT_EQ(renderedScale(viewport, rendering), 70.0f);
        EXPECT_FLOAT_EQ(rendering.getSettings().ortho_scale, 70.0f);
    }

    TEST_F(OrthographicZoomTest, PerspectiveHomeDoesNotChangeOrthographicScaleSetting) {
        Viewport viewport(200, 200);
        InputController controller(nullptr, viewport);
        RenderingManager rendering;
        configure(rendering);
        auto settings = rendering.getSettings();
        settings.orthographic = false;
        settings.ortho_scale = 2.14f;
        rendering.updateSettings(settings);

        lfs::core::events::cmd::ResetCamera{}.emit();

        EXPECT_FLOAT_EQ(rendering.getSettings().ortho_scale, 2.14f);
    }

    TEST_F(OrthographicZoomTest, SecondaryWheelZoomDoesNotChangePrimaryScale) {
        Viewport primary(200, 200);
        primary.ortho_scale_override = 100.0f;
        InputController controller(nullptr, primary);
        RenderingManager rendering;
        configure(rendering);
        rendering.restoreSplitViewMode(SplitViewMode::IndependentDual, primary);
        auto& secondary = rendering.resolvePanelViewport(primary, SplitViewPanelId::Right);
        secondary.ortho_scale_override = 200.0f;
        // SDL's uninitialized pointer is at (0, 0); place that inside the right panel.
        controller.updateViewportBounds(-150, 0, 200, 200);
        controller.handleScroll(0.0, 1.0);
        EXPECT_NEAR(renderedScale(secondary, rendering), 220.0f, 1e-4f);
        EXPECT_FLOAT_EQ(renderedScale(primary, rendering), 100.0f);
        EXPECT_FLOAT_EQ(rendering.getSettings().ortho_scale, 70.0f);
    }

    TEST_F(OrthographicZoomTest, PointCloudCropRolesKeepDistinctVisibleGuideColors) {
        for (const bool reverse : {false, true}) {
            SCOPED_TRACE(reverse);
            VisualizerImpl viewer(projectOptions());
            auto& viewport = viewer.getViewport();
            viewport.windowSize = {400, 200};
            viewport.setViewMatrix(glm::mat3(1.0f), {0.0f, 0.0f, 10.0f});
            viewport.ortho_scale_override = 60.0f;
            auto* rendering = viewer.getRenderingManager();
            configure(*rendering);
            auto settings = rendering->getSettings();
            settings.show_crop_box = true;
            settings.show_coord_axes = false;
            rendering->updateSettings(settings);
            auto* manager = viewer.getSceneManager();
            auto& scene = manager->getScene();
            // The dataset point cloud that training starts from owns the ROI and the Crop.
            const auto cloud = scene.addPointCloud(
                "Cloud",
                std::make_shared<core::PointCloud>(
                    core::Tensor::from_vector({-1.f, 0.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f}, {3, 3}, core::Device::CPU),
                    core::Tensor::ones({3, 3}, core::Device::CPU)),
                scene.addDataset("Dataset"));
            ASSERT_NE(cloud, core::NULL_NODE);
            const auto make = [&](const core::CropRole role, const core::NodeType shape) -> core::NodeId {
                if (shape == core::NodeType::CROPBOX)
                    return cap::ensureCropBox(*manager, rendering, cloud, role).value_or(core::NULL_NODE);
                if (shape == core::NodeType::ELLIPSOID)
                    return cap::ensureEllipsoid(*manager, rendering, cloud, role).value_or(core::NULL_NODE);
                core::CropPolygonData data;
                data.vertices = {{-1.f, -1.f}, {1.f, -1.f}, {0.f, 1.f}};
                data.half_depth = 1.f;
                data.role = role;
                const auto polygon = cap::createCropPolygon(*manager, rendering, cloud, data, glm::mat4(1.0f));
                return polygon ? *polygon : core::NULL_NODE;
            };
            const auto first_role = reverse ? core::CropRole::Secondary : core::CropRole::Primary;
            const auto second_role = reverse ? core::CropRole::Primary : core::CropRole::Secondary;
            ASSERT_NE(make(first_role, core::NodeType::CROPBOX), core::NULL_NODE);
            ASSERT_NE(make(second_role, core::NodeType::CROPBOX), core::NULL_NODE);
            // The ROI is a box or a polygon; the Crop also takes an ellipsoid.
            for (const auto roi_shape : {core::NodeType::CROPBOX, core::NodeType::CROP_POLYGON}) {
                for (const auto crop_shape : {core::NodeType::CROPBOX, core::NodeType::ELLIPSOID, core::NodeType::CROP_POLYGON}) {
                    SCOPED_TRACE(std::to_string(static_cast<int>(roi_shape)) + "/" + std::to_string(static_cast<int>(crop_shape)));
                    const auto roi = make(core::CropRole::Primary, roi_shape);
                    const auto crop = make(core::CropRole::Secondary, crop_shape);
                    ASSERT_NE(roi, core::NULL_NODE);
                    ASSERT_NE(crop, core::NULL_NODE);
                    ASSERT_NE(roi, crop);
                    for (const auto selected : {roi, crop}) {
                        manager->selectNode(selected);
                        const auto result = overlays(viewer);
                        bool purple = false;
                        bool yellow = false;
                        for (const auto& vertex : result.shape_overlay_triangles) {
                            const auto& c = vertex.color;
                            purple |= c.r > 0.4f && c.b > 0.6f && c.g < 0.7f;
                            yellow |= c.r > 0.8f && c.g > 0.8f && c.b < 0.2f;
                        }
                        EXPECT_TRUE(purple) << "ROI outline missing";
                        EXPECT_TRUE(yellow) << "Crop outline missing";
                    }
                }
            }
        }
    }

    TEST_F(OrthographicZoomTest, FrustumCacheAndGridRespectViewportScale) {
        // core::Camera keeps its transforms on the device; the CPU-only CI runners have none.
        if (int devices = 0; cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
            GTEST_SKIP() << "CUDA device unavailable";
        VisualizerImpl viewer(projectOptions());
        auto& viewport = viewer.getViewport();
        viewport.windowSize = {400, 200};
        viewport.setViewMatrix(glm::mat3(1.0f), {0.0f, 0.0f, 10.0f});
        viewport.ortho_scale_override = 100.0f;
        auto* rendering = viewer.getRenderingManager();
        configure(*rendering);
        auto settings = rendering->getSettings();
        settings.show_camera_frustums = true;
        rendering->updateSettings(settings);
        auto& scene = viewer.getSceneManager()->getScene();
        const auto group = scene.addCameraGroup("Cameras", scene.addGroup("Dataset"), 1);
        scene.addCamera("camera", group, std::make_shared<core::Camera>(core::Tensor::eye(3, core::Device::CPU), core::Tensor::zeros({3}, core::Device::CPU), 100.0f, 100.0f, 32.0f, 32.0f, core::Tensor(), core::Tensor(), core::CameraModelType::PINHOLE, "camera", std::filesystem::path{}, std::filesystem::path{}, 64, 64, 0));

        const auto first = overlays(viewer);
        ASSERT_FALSE(first.grid_overlays.empty());
        ASSERT_NE(first.frustum_overlay_data, nullptr);
        ASSERT_FALSE(first.frustum_overlay_data->frustum_batches.empty());
        EXPECT_FLOAT_EQ(first.frustum_overlay_data->frustum_batches.front().focal_x, 100.0f);
        EXPECT_NEAR(first.grid_overlays.front().projection[0][0], 0.5f, 1e-5f);

        // Subpixel scale drift must not rebuild the cached screen-space outlines.
        viewport.ortho_scale_override = std::nextafter(100.0f, 101.0f);
        const auto stable = overlays(viewer);
        EXPECT_TRUE(stable.frustum_overlay_data->frustum_batches.front().focal_x == 100.0f);

        // A panel override can change without global settings or camera pose changing.
        viewport.ortho_scale_override = 200.0f;
        const auto second = overlays(viewer);
        ASSERT_FALSE(second.frustum_overlay_data->frustum_batches.empty());
        EXPECT_FLOAT_EQ(second.frustum_overlay_data->frustum_batches.front().focal_x, 200.0f);
        EXPECT_NEAR(second.grid_overlays.front().projection[0][0], 1.0f, 1e-5f);

        // Python/project overrides can be much smaller than wheel zoom's minimum.
        viewport.ortho_scale_override = 1.0e-4f;
        (void)overlays(viewer);
        viewport.ortho_scale_override = 2.0e-4f;
        const auto small = overlays(viewer);
        EXPECT_EQ(small.frustum_overlay_data->frustum_batches.front().focal_x, 2.0e-4f);

        // An unusable override resolves to the default like every projection consumer.
        viewport.ortho_scale_override = 1.0e-6f;
        const auto unusable = overlays(viewer);
        EXPECT_EQ(unusable.frustum_overlay_data->frustum_batches.front().focal_x,
                  lfs::rendering::DEFAULT_ORTHO_SCALE);
    }
} // namespace lfs::vis
