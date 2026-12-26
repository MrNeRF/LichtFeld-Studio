/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/editor_context.hpp"
#include "core/environment_math.hpp"
#include "core/error.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/event_bridge.hpp"
#include "core/events.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/memory_pressure.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/services.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor.hpp"
#include "core/tensor_backend.hpp"
#include "core/training_manager.hpp"
#include "cuda_backend_test.hpp"
#include "gui/volume_guide_visibility.hpp"
#include "input/key_codes.hpp"
#include "io/cache_image_loader.hpp"
#include "io/loader.hpp"
#include "io/session_chapters.hpp"
#include "operation/undo_history.hpp"
#include "operator/operator_registry.hpp"
#include "operator/ops/depth_window_ops.hpp"
#include "operator/ops/selection_ops.hpp"
#include "project/session_state.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/graphics_external_tensor.hpp"
#include "rendering/passes/vulkan_environment_pass.hpp"
#include "rendering/passes/vulkan_viewport_pass.hpp"
#include "rendering/render_constants.hpp"
#include "rendering/rendering.hpp"
#include "rendering/vksplat_viewport_renderer.hpp"
#include "rendering/vulkan_view_render_state.hpp"
#include "screen/screen_service.hpp"
#include "selection/selection_service.hpp"
#include "tools/selection_tool.hpp"
#include "tools/unified_tool_registry.hpp"
#include "training/trainer.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/gui_capabilities.hpp"
#include "visualizer/rendering/gt_comparison_cache_utils.hpp"
#include "visualizer/rendering/gt_comparison_geometry.hpp"
#include "visualizer/rendering/render_pass.hpp"
#include "visualizer/rendering/rendering_manager.hpp"
#include "visualizer/rendering/rendering_manager_split_view.hpp"
#include "visualizer/rendering/scene_overlay_params.hpp"
#include "visualizer/rendering/split_capture_compositor.hpp"
#include "visualizer/rendering/split_view_service.hpp"
#include "visualizer/rendering/stale_frame_guard.hpp"
#include "visualizer/rendering/viewport_artifact_service.hpp"
#include "visualizer/rendering/viewport_frame_lifecycle_service.hpp"
#include "visualizer/rendering/viewport_interop_service.hpp"
#include "visualizer/rendering/viewport_overlay_service.hpp"
#include "visualizer/rendering/viewport_request_builder.hpp"
#include "visualizer/scene/scene_manager.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer_impl.hpp"
#include "window/vulkan_barrier2.hpp"
#include "window/vulkan_context.hpp"
#include "window/window_manager.hpp"

#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace lfs::vis {

    TEST(CameraMetricsStatusTest, DistinguishesUninitializedSessionFromMetricFailure) {
        const auto needs_session = AppStore::CameraMetrics::unavailable(17, 7000, false);
        EXPECT_EQ(needs_session.camera_id, 17);
        EXPECT_EQ(needs_session.iteration, 7000);
        EXPECT_EQ(needs_session.status, AppStore::CameraMetricsStatus::NeedsInitializedTrainingSession);
        EXPECT_FALSE(needs_session.ssim.has_value());

        const auto calculation_failed = AppStore::CameraMetrics::unavailable(17, 7000, true);
        EXPECT_EQ(calculation_failed.status, AppStore::CameraMetricsStatus::CalculationFailed);
    }

    TEST(CameraMetricsStatusTest, SuccessfulMetricStateRemainsAvailable) {
        AppStore::CameraMetrics metrics;
        metrics.camera_id = 17;
        metrics.iteration = 7000;
        metrics.psnr = 28.5f;
        metrics.ssim = 0.91f;
        EXPECT_EQ(metrics.status, AppStore::CameraMetricsStatus::Available);
        EXPECT_FLOAT_EQ(metrics.psnr, 28.5f);
        ASSERT_TRUE(metrics.ssim.has_value());
        EXPECT_FLOAT_EQ(*metrics.ssim, 0.91f);
    }

    TEST(CameraMetricsStatusTest, OverlayConfigTracksUnavailableStatus) {
        AppStore::GTMetricsOverlayConfig config;
        EXPECT_EQ(config.metrics_status, AppStore::CameraMetricsStatus::Available);
        config.metrics_status = AppStore::CameraMetricsStatus::NeedsInitializedTrainingSession;
        EXPECT_NE(config, AppStore::GTMetricsOverlayConfig{});
    }

    TEST(EnvironmentCompositingTest, EnvironmentIdentityCopyCannotAllocate) {
        // Copying pane metadata into the frame and lazy capture must not need
        // allocation-capable ownership copies of the environment path.
        EXPECT_TRUE((std::is_nothrow_copy_constructible_v<decltype(VulkanEnvironmentParams::map_path)>));
        EXPECT_TRUE((std::is_nothrow_copy_assignable_v<decltype(VulkanEnvironmentParams::map_path)>));
    }

    TEST(EnvironmentCompositingTest, FrameAndCaptureShareEnvironmentIdentityAfterSettingsChange) {
        auto path = std::make_shared<const std::filesystem::path>("environments/example/long/environment-map.hdr");
        VulkanSplitViewParams panels;
        panels.left.environment.map_path = panels.right.environment.map_path = path;
        VulkanMeshFrame frame;
        frame.split_view = panels;
        const auto capture = [params = panels] { return params; };
        path = std::make_shared<const std::filesystem::path>("environments/replacement.hdr");
        panels.left.environment.map_path = panels.right.environment.map_path = path;
        const auto captured = capture();
        EXPECT_EQ(frame.split_view.left.environment.map_path, captured.left.environment.map_path);
        EXPECT_EQ(captured.left.environment.map_path, captured.right.environment.map_path);
        EXPECT_EQ(*captured.left.environment.map_path, "environments/example/long/environment-map.hdr");
        EXPECT_NE(captured.left.environment.map_path, path);
    }

    TEST(EnvironmentCompositingTest, ScenePanelsPreserveAlphaForEnvironment) {
        RenderSettings settings;
        settings.environment_mode = EnvironmentBackgroundMode::Equirectangular;
        settings.environment_map_path = "sky.hdr";
        for (const auto mode : {SplitViewMode::Disabled,
                                SplitViewMode::NodeComparison}) {
            settings.split_view_mode = mode;
            EXPECT_TRUE(environmentBackgroundUsesTransparentViewerCompositing(settings));
        }
    }

    TEST(EnvironmentCompositingTest, SolidEmptyAndGroundTruthKeepOpaqueRendering) {
        RenderSettings settings;
        for (const auto mode : {SplitViewMode::Disabled,
                                SplitViewMode::NodeComparison, SplitViewMode::GTComparison}) {
            settings.split_view_mode = mode;
            settings.environment_mode = EnvironmentBackgroundMode::SolidColor;
            settings.environment_map_path = "sky.hdr";
            EXPECT_FALSE(environmentBackgroundUsesTransparentViewerCompositing(settings));
            settings.environment_mode = EnvironmentBackgroundMode::Equirectangular;
            settings.environment_map_path.clear();
            EXPECT_FALSE(environmentBackgroundUsesTransparentViewerCompositing(settings));
        }
        settings.environment_map_path = "sky.hdr";
        EXPECT_FALSE(environmentBackgroundUsesTransparentViewerCompositing(settings));
    }

    TEST(EnvironmentCompositingTest, SplitCaptureCompositesAlphaAndPreservesOpaquePanels) {
        constexpr int width = 64;
        constexpr int height = 16;
        const auto path = std::filesystem::temp_directory_path() /
                          ("split-environment-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".hdr");
        {
            std::ofstream file(path, std::ios::binary);
            file << "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 4\n";
            const unsigned char pixel[]{128, 64, 32, 129};
            for (int i = 0; i < 16; ++i) {
                file.write(reinterpret_cast<const char*>(pixel), sizeof(pixel));
            }
        }
        const glm::vec3 sky{0.90549245f, 0.80251510f, 0.63960122f};
        for (const bool exact : {false, true}) {
            for (const bool normalize : {false, true}) {
                for (const float alpha : {0.0f, 0.5f, 1.0f}) {
                    std::vector<float> pixels(4 * width * height, 0.25f);
                    std::fill(pixels.begin() + 3 * width * height, pixels.end(), alpha);
                    auto image = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::from_vector(
                        pixels, {4, height, width}, lfs::core::Device::CPU));
                    SplitViewCpuDesc params;
                    params.exact_texel_sampling = exact;
                    params.content_rect = {0, 0, width, height};
                    params.left.image = params.right.image = image;
                    params.left.end_position = params.right.start_position = 0.5f;
                    for (auto* panel : {&params.left, &params.right}) {
                        panel->normalize_x_to_panel = normalize;
                        panel->environment.enabled = true;
                        panel->environment.map_path = std::make_shared<const std::filesystem::path>(path);
                        panel->environment.viewport_size = {width, height};
                        panel->environment.intrinsics = {32, 32, 32, 8};
                    }
                    const auto capture = RenderingManager::composeSplitViewCpu(params, {width, height});
                    ASSERT_TRUE(capture);
                    const auto* actual = capture->ptr<float>();
                    for (const int x : {0, width - 1}) {
                        for (int channel = 0; channel < 3; ++channel) {
                            EXPECT_NEAR(actual[x * 3 + channel], 0.25f * alpha + sky[channel] * (1.0f - alpha), 1e-5f);
                        }
                    }
                    params.left.environment.enabled = params.right.environment.enabled = false;
                    const auto opaque = RenderingManager::composeSplitViewCpu(params, {width, height});
                    ASSERT_TRUE(opaque);
                    for (const int x : {0, width - 1}) {
                        for (int channel = 0; channel < 3; ++channel) {
                            EXPECT_FLOAT_EQ(opaque->ptr<float>()[x * 3 + channel], 0.25f);
                        }
                    }
                }
            }
        }
        std::filesystem::remove(path);
    }

    TEST(EnvironmentCompositingTest, PremultipliedFloatHwcSplitCaptureAppliesAlphaExactlyOnce) {
        // Regression for P1.16: readOutputImageRgba() returns premultiplied Float32 HWC.
        // A 50%-opaque pure red pixel (straight=(1,0,0), a=0.50 -> premul=(0.50,0,0,0.50))
        // composited over black must produce red == 0.50 (NOT double-multiplied 0.25).
        constexpr int width = 8;
        constexpr int height = 8;
        std::vector<float> premul_hwc(static_cast<size_t>(height) * width * 4, 0.0f);
        for (int i = 0; i < width * height; ++i) {
            premul_hwc[i * 4 + 0] = 0.50f;
            premul_hwc[i * 4 + 1] = 0.00f;
            premul_hwc[i * 4 + 2] = 0.00f;
            premul_hwc[i * 4 + 3] = 0.50f;
        }
        auto premul_tensor = std::make_shared<lfs::core::Tensor>(
            lfs::core::Tensor::from_vector(premul_hwc, {size_t{height}, size_t{width}, size_t{4}}, lfs::core::Device::CPU));
        auto straight = RenderingManager::unpremultiplyRgbaToStraight(premul_tensor);
        ASSERT_TRUE(straight && straight->is_valid());
        const float* sp = straight->ptr<float>();
        EXPECT_NEAR(sp[0], 1.00f, 1e-5f);
        EXPECT_NEAR(sp[1], 0.00f, 1e-5f);
        EXPECT_NEAR(sp[2], 0.00f, 1e-5f);
        EXPECT_NEAR(sp[3], 0.50f, 1e-5f);

        // Round-trip back to premultiplied restores exact (0.50, 0, 0, 0.50).
        auto repremul = RenderingManager::premultiplyRgba(straight);
        ASSERT_TRUE(repremul && repremul->is_valid());
        EXPECT_NEAR(repremul->ptr<float>()[0], 0.50f, 1e-5f);
        EXPECT_NEAR(repremul->ptr<float>()[3], 0.50f, 1e-5f);

        // Composite over solid black skybox snapshot -> red output must equal 0.50, not 0.25!
        auto black_sky = std::make_shared<lfs::core::SkyboxSHSnapshot>();
        black_sky->degree = 0;
        constexpr float inv_c0 = 1.0f / 0.28209479177387814f;
        black_sky->coeffs[0] = -0.5f * inv_c0;
        black_sky->coeffs[1] = -0.5f * inv_c0;
        black_sky->coeffs[2] = -0.5f * inv_c0;

        SplitViewCpuDesc params;
        params.content_rect = {0, 0, width, height};
        params.left.image = params.right.image = straight;
        params.left.end_position = params.right.start_position = 0.5f;
        for (auto* panel : {&params.left, &params.right}) {
            panel->environment.enabled = true;
            panel->environment.skybox_sh = black_sky;
            panel->environment.viewport_size = {width, height};
            panel->environment.intrinsics = {32, 32, 4, 4};
        }
        const auto capture = RenderingManager::composeSplitViewCpu(params, {width, height});
        ASSERT_TRUE(capture && capture->is_valid());
        const float* out = capture->ptr<float>();
        EXPECT_NEAR(out[0], 0.50f, 1e-4f);
        EXPECT_NEAR(out[1], 0.00f, 1e-4f);
        EXPECT_NEAR(out[2], 0.00f, 1e-4f);
    }

    TEST(EnvironmentCompositingTest, TransparentExportFallbackFailsClosedWhenDirectRgbaUnavailable) {
        SceneManager scene_manager;
        auto& scene = scene_manager.getScene();
        auto splat = std::make_unique<lfs::core::SplatData>();
        splat->means() = lfs::core::Tensor::zeros({1, 3}, lfs::core::Device::CUDA);
        splat->sh0() = lfs::core::Tensor::zeros({1, 1, 3}, lfs::core::Device::CUDA);
        splat->scaling_raw() = lfs::core::Tensor::zeros({1, 3}, lfs::core::Device::CUDA);
        splat->rotation_raw() =
            lfs::core::Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, lfs::core::Device::CUDA);
        splat->opacity_raw() = lfs::core::Tensor::zeros({1, 1}, lfs::core::Device::CUDA);
        scene.addSplat("model", std::move(splat));
        scene_manager.changeContentType(SceneManager::ContentType::SplatFiles);

        lfs::vis::screen::ScreenService manager_views;
        RenderingManager mgr{manager_views};
        RenderingManager::ExportImageRequest req{
            .rotation = glm::mat3(1.0f),
            .translation = glm::vec3(0.0f, 0.0f, 3.0f),
            .focal_length_mm = 35.0f,
            .width = 16,
            .height = 16,
            .mode = ExportPostProcessMode::Transparent};
        const auto res = mgr.renderTransparentExportFallback(&scene_manager, req);
        ASSERT_FALSE(res.has_value());
        EXPECT_EQ(res.error().code(), lfs::ErrorCode::FailedPrecondition);
        EXPECT_NE(res.error().user_message().find("direct RGBA render failed"), std::string::npos);
    }

    TEST(EnvironmentCompositingTest, SkyboxModeRequiresLearnedSnapshotAndCompositesDisplaySrgb) {
        RenderSettings settings;
        settings.environment_mode = EnvironmentBackgroundMode::Skysphere;
        EXPECT_FALSE(environmentBackgroundEnabled(settings, false));
        EXPECT_TRUE(environmentBackgroundEnabled(settings, true));
        for (const auto mode : {SplitViewMode::Disabled, SplitViewMode::IndependentDual, SplitViewMode::NodeComparison}) {
            settings.split_view_mode = mode;
            EXPECT_TRUE(environmentBackgroundUsesTransparentViewerCompositing(settings, true));
        }
        settings.split_view_mode = SplitViewMode::GTComparison;
        EXPECT_FALSE(environmentBackgroundUsesTransparentViewerCompositing(settings, true));

        // Directional SH1 skybox: zenith=(0.75,0.80,0.85), nadir=(0,0,0.05).
        auto snapshot = std::make_shared<lfs::core::SkyboxSHSnapshot>();
        snapshot->degree = 1;
        snapshot->revision = 42;
        constexpr float inv_c0 = 1.0f / 0.28209479177387814f;
        constexpr float inv_c1 = 1.0f / 0.4886025119029199f;
        snapshot->coeffs[0] = (0.35f - 0.5f) * inv_c0;
        snapshot->coeffs[1] = (0.40f - 0.5f) * inv_c0;
        snapshot->coeffs[2] = (0.45f - 0.5f) * inv_c0;
        snapshot->coeffs[3] = snapshot->coeffs[4] = snapshot->coeffs[5] = 0.40f * inv_c1;

        const glm::mat3 eff = computeSkyboxEffectiveRotation(
            lfs::rendering::DATA_TO_VISUALIZER_WORLD_AXES, 0.0f, glm::mat3(1.0f));
        const glm::vec3 up = eff * glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 dn = eff * glm::vec3(0.0f, -1.0f, 0.0f);
        const auto zenith = lfs::core::eval_skybox_sh_rgb(*snapshot, up.x, up.y, up.z);
        const auto nadir = lfs::core::eval_skybox_sh_rgb(*snapshot, dn.x, dn.y, dn.z);
        EXPECT_NEAR(zenith[0], 0.75f, 1e-4f);
        EXPECT_NEAR(zenith[2], 0.85f, 1e-4f);
        EXPECT_NEAR(nadir[0], 0.0f, 1e-4f);
        EXPECT_NEAR(nadir[2], 0.05f, 1e-4f);

        // Ortho parallel rays + off-center top-origin cy=20 optical axis.
        const glm::mat3 eye(1.0f);
        const auto ortho = lfs::core::envmath::environmentWorldDirection(
            0.0f, 0.0f, 100.0f, 100.0f, false, 50.0f, 50.0f, 50.0f, 20.0f, &eye[0][0], true);
        EXPECT_NEAR(ortho.z, -1.0f, 1e-6f);
        const auto at_cy = lfs::core::envmath::environmentWorldDirection(
            49.5f, 19.5f, 100.0f, 100.0f, false, 50.0f, 50.0f, 50.0f, 20.0f, &eye[0][0], false);
        EXPECT_NEAR(at_cy.z, -1.0f, 1e-6f);

        // Split-view CPU composite evaluates SH skybox directly in display sRGB.
        constexpr int W = 16, H = 16;
        std::vector<float> pixels(4 * W * H, 0.2f);
        std::fill(pixels.begin() + 3 * W * H, pixels.end(), 0.25f);
        auto img = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::from_vector(pixels, {4, H, W}, lfs::core::Device::CPU));
        const glm::mat3 look_up(glm::vec3(1, 0, 0), glm::vec3(0, 0, 1), glm::vec3(0, -1, 0));
        SplitViewCpuDesc sp;
        sp.content_rect = {0, 0, W, H};
        sp.left.image = sp.right.image = img;
        sp.left.end_position = sp.right.start_position = 0.5f;
        for (auto* panel : {&sp.left, &sp.right}) {
            panel->environment.enabled = true;
            panel->environment.skybox_sh = snapshot;
            panel->environment.skybox_world_to_data = lfs::rendering::DATA_TO_VISUALIZER_WORLD_AXES;
            panel->environment.camera_to_world = look_up;
            panel->environment.viewport_size = {W, H};
            panel->environment.intrinsics = {1000.0f, 1000.0f, W * 0.5f, H * 0.5f};
        }
        const auto capture = RenderingManager::composeSplitViewCpu(sp, {W, H});
        ASSERT_TRUE(capture);
        const float* p = capture->ptr<float>();
        const size_t c_idx = (static_cast<size_t>(H / 2) * W + 2) * 3;
        EXPECT_NEAR(p[c_idx + 0], 0.2f * 0.25f + 0.75f * 0.75f, 1e-2f);
        EXPECT_NEAR(p[c_idx + 2], 0.2f * 0.25f + 0.85f * 0.75f, 1e-2f);

        screen::ScreenService mgr_views;
        RenderingManager mgr(mgr_views);
        EXPECT_FALSE(mgr.hasLearnedSkybox());
        mgr.setLearnedSkybox(snapshot);
        EXPECT_EQ(mgr.learnedSkyboxSnapshot()->revision, 42u);
        mgr.clearLearnedSkybox();
        EXPECT_FALSE(mgr.hasLearnedSkybox());
    }

    TEST(EnvironmentCompositingTest, ProjectViewAutoEnablesSkyboxAndRespectsExplicitMode) {
        auto snapshot = std::make_shared<lfs::core::SkyboxSHSnapshot>();
        snapshot->degree = 3;
        snapshot->revision = 202;
        snapshot->coeffs[0] = 0.6f;

        const auto view_dom = lfs::io::project::default_session_chapter_dom(lfs::io::project::SessionJsonChapterKind::View);
        const auto settings_json = view_dom.get_json("render_settings");
        ASSERT_TRUE(settings_json.has_value());
        const auto parsed = project::renderSettingsFromProjectJson(*settings_json);
        ASSERT_TRUE(parsed);
        EXPECT_FALSE(project::isProjectEnvironmentModeExplicit(*settings_json, parsed->environment_mode));

        // Both restore orders auto-enable Skybox for non-explicit SolidColor VIEW.
        for (const bool view_first : {true, false}) {
            screen::ScreenService mgr_views;
            RenderingManager mgr(mgr_views);
            if (view_first) {
                mgr.restoreSettingsFromProject(*parsed, false);
                mgr.setLearnedSkybox(snapshot, true);
            } else {
                mgr.setLearnedSkybox(snapshot, true);
                mgr.restoreSettingsFromProject(*parsed, false);
            }
            EXPECT_EQ(mgr.getSettings().environment_mode, EnvironmentBackgroundMode::Skysphere);
            EXPECT_FALSE(mgr.isEnvironmentModeExplicit());

            // User switch back to SolidColor marks mode explicit and survives round-trip in both orders.
            auto user_solid = mgr.getSettings();
            user_solid.environment_mode = EnvironmentBackgroundMode::SolidColor;
            ASSERT_TRUE(mgr.updateSettingsFromUser(user_solid));
            EXPECT_TRUE(mgr.isEnvironmentModeExplicit());

            auto saved_json = project::renderSettingsToProjectJson(mgr.getSettings());
            saved_json["environment_mode_explicit"] = mgr.isEnvironmentModeExplicit();
            auto saved_dom = view_dom;
            ASSERT_TRUE(lfs::io::project::merge_session_chapter_known_state(
                saved_dom, lfs::io::JsonChapterDom::Json{{"render_settings", saved_json}}));
            EXPECT_TRUE(lfs::io::project::validate_session_chapter_dom(
                lfs::io::project::SessionJsonChapterKind::View, saved_dom));

            const auto reloaded_json = saved_dom.get_json("render_settings");
            const auto reloaded = project::renderSettingsFromProjectJson(*reloaded_json);
            ASSERT_TRUE(reloaded && project::isProjectEnvironmentModeExplicit(*reloaded_json, reloaded->environment_mode));

            screen::ScreenService reopen_views;
            RenderingManager reopen(reopen_views);
            if (view_first) {
                reopen.restoreSettingsFromProject(*reloaded, true);
                reopen.setLearnedSkybox(snapshot, true);
            } else {
                reopen.setLearnedSkybox(snapshot, true);
                reopen.restoreSettingsFromProject(*reloaded, true);
            }
            EXPECT_EQ(reopen.getSettings().environment_mode, EnvironmentBackgroundMode::SolidColor);
            EXPECT_TRUE(reopen.isEnvironmentModeExplicit());
        }

        // Non-SolidColor modes (e.g. Equirectangular) without explicit flag are always explicit.
        auto hdri_dom = view_dom;
        ASSERT_TRUE(hdri_dom.set("render_settings.environment_mode", 1));
        EXPECT_TRUE(project::isProjectEnvironmentModeExplicit(
            *hdri_dom.get_json("render_settings"), EnvironmentBackgroundMode::Equirectangular));

        // Skysphere mode keeps legacy environment_mode within [0, 1] for v0.5.4 compatibility
        // while preserving Skysphere round-trip, legacy 2 reads, and older-reader Equirectangular edits.
        RenderSettings sky_settings;
        sky_settings.environment_mode = EnvironmentBackgroundMode::Skysphere;
        const auto sky_json = project::renderSettingsToProjectJson(sky_settings);
        ASSERT_TRUE(sky_json.contains("environment_mode"));
        EXPECT_EQ(sky_json.at("environment_mode").get<int>(), 0);
        EXPECT_EQ(sky_json.at("environment_mode_skysphere").get<bool>(), true);
        const auto sky_restored = project::renderSettingsFromProjectJson(sky_json);
        ASSERT_TRUE(sky_restored);
        EXPECT_EQ(sky_restored->environment_mode, EnvironmentBackgroundMode::Skysphere);

        // Legacy nightly project that wrote environment_mode == 2 without the boolean flag still loads.
        auto legacy_two_json = sky_json;
        legacy_two_json["environment_mode"] = 2;
        legacy_two_json.erase("environment_mode_skysphere");
        const auto legacy_two_restored = project::renderSettingsFromProjectJson(legacy_two_json);
        ASSERT_TRUE(legacy_two_restored);
        EXPECT_EQ(legacy_two_restored->environment_mode, EnvironmentBackgroundMode::Skysphere);

        // If an older build switches environment_mode to Equirectangular (1) while retaining
        // environment_mode_skysphere == true, Equirectangular wins.
        auto older_edited_json = sky_json;
        older_edited_json["environment_mode"] = 1;
        const auto older_edited_restored = project::renderSettingsFromProjectJson(older_edited_json);
        ASSERT_TRUE(older_edited_restored);
        EXPECT_EQ(older_edited_restored->environment_mode, EnvironmentBackgroundMode::Equirectangular);

        // Switching from Skysphere back to SolidColor clears environment_mode_skysphere on merge.
        auto merged_dom = view_dom;
        ASSERT_TRUE(lfs::io::project::merge_session_chapter_known_state(
            merged_dom, lfs::io::JsonChapterDom::Json{{"render_settings", sky_json}}));
        RenderSettings solid_settings;
        solid_settings.environment_mode = EnvironmentBackgroundMode::SolidColor;
        ASSERT_TRUE(lfs::io::project::merge_session_chapter_known_state(
            merged_dom,
            lfs::io::JsonChapterDom::Json{{"render_settings", project::renderSettingsToProjectJson(solid_settings)}}));
        const auto cleared_json = merged_dom.get_json("render_settings");
        ASSERT_TRUE(cleared_json.has_value());
        EXPECT_EQ(cleared_json->at("environment_mode_skysphere").get<bool>(), false);
        const auto cleared_restored = project::renderSettingsFromProjectJson(*cleared_json);
        ASSERT_TRUE(cleared_restored);
        EXPECT_EQ(cleared_restored->environment_mode, EnvironmentBackgroundMode::SolidColor);
    }

    TEST(EnvironmentCompositingTest, SkyboxBasisFollowsOwningTrainingNodeAndVideoCompositeSupportsSkybox) {
        SceneManager scene_manager;
        auto& scene = scene_manager.getScene();
        auto make_splat = [] {
            auto s = std::make_unique<lfs::core::SplatData>();
            s->means() = lfs::core::Tensor::zeros({1, 3}, lfs::core::Device::CUDA);
            s->sh0() = lfs::core::Tensor::zeros({1, 1, 3}, lfs::core::Device::CUDA);
            s->scaling_raw() = lfs::core::Tensor::zeros({1, 3}, lfs::core::Device::CUDA);
            s->rotation_raw() = lfs::core::Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {1, 4}, lfs::core::Device::CUDA);
            s->opacity_raw() = lfs::core::Tensor::zeros({1, 1}, lfs::core::Device::CUDA);
            return s;
        };
        const auto other_id = scene.addSplat("extra_ply", make_splat());
        const auto train_id = scene.addSplat("training_model", make_splat());
        scene.setTrainingModelNode(scene.getNodeById(train_id)->uuid);

        const glm::mat4 rot_y = glm::rotate(glm::mat4(1.0f), glm::half_pi<float>(), glm::vec3(0, 1, 0));
        const glm::mat4 rot_x = glm::rotate(glm::mat4(1.0f), glm::half_pi<float>(), glm::vec3(1, 0, 0));
        scene.setNodeTransform("extra_ply", rot_y);
        scene.setNodeTransform("training_model", rot_x);
        scene_manager.changeContentType(SceneManager::ContentType::SplatFiles);

        const glm::mat3 expected = glm::transpose(lfs::rendering::orthonormalizedRotation(
            lfs::rendering::dataWorldTransformToVisualizerWorld(rot_x)));
        for (const bool hide_other : {false, true}) {
            if (hide_other)
                scene.setNodeVisibility(other_id, false);
            const auto state = scene_manager.buildRenderState({.metadata_only = true});
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < 3; ++r)
                    EXPECT_NEAR(state.skybox_world_to_data[c][r], expected[c][r], 1e-5f);
        }

        // Video composite evaluates SH skybox directly without loading map_path.
        auto engine = lfs::rendering::RenderingEngine::create();
        ASSERT_NE(engine, nullptr);
        auto sky = std::make_shared<lfs::core::SkyboxSHSnapshot>();
        sky->degree = 1;
        sky->revision = 7;
        constexpr float inv_c0 = 1.0f / 0.28209479177387814f;
        sky->coeffs[0] = (0.20f - 0.5f) * inv_c0;
        sky->coeffs[1] = (0.40f - 0.5f) * inv_c0;
        sky->coeffs[2] = (0.80f - 0.5f) * inv_c0;
        lfs::rendering::VideoCompositeFrameRequest req;
        req.viewport.size = req.frame_view.size = {8, 8};
        req.frame_view.orthographic = true;
        req.environment.enabled = true;
        req.environment.map_path = "/nonexistent/stale_hdri_must_not_be_loaded.hdr";
        req.environment.skybox_sh = sky;
        req.environment.skybox_world_to_data = lfs::rendering::DATA_TO_VISUALIZER_WORLD_AXES;
        const auto composited = engine->renderVideoCompositeFrame(std::nullopt, req);
        ASSERT_TRUE(composited) << composited.error();
        const auto host = composited->cpu().contiguous();
        const float* ptr = host.ptr<float>();
        EXPECT_NEAR(ptr[0], 0.20f, 1e-3f);
        EXPECT_NEAR(ptr[64], 0.40f, 1e-3f);
        EXPECT_NEAR(ptr[128], 0.80f, 1e-3f);
    }

    TEST(EnvironmentCompositingTest, VulkanEnvironmentPassAnalyticSkyboxIgnoresQuadFlipY) {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO))
            GTEST_SKIP() << SDL_GetError();
        struct VideoGuard {
            ~VideoGuard() { SDL_QuitSubSystem(SDL_INIT_VIDEO); }
        } video_guard;
        std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)> window(
            SDL_CreateWindow("Env pass test", 64, 64, SDL_WINDOW_VULKAN | SDL_WINDOW_HIDDEN), SDL_DestroyWindow);
        if (!window)
            GTEST_SKIP() << SDL_GetError();
        VulkanContext context;
        if (!context.init(window.get(), 64, 64))
            GTEST_SKIP() << context.lastError();

        constexpr std::uint32_t kW = 64, kH = 64;
        const VkDevice dev = context.device();
        const VmaAllocator alloc = context.allocator();

        auto make_quad = [&](const bool flip_y) {
            const float tv = flip_y ? 1.0f : 0.0f, bv = flip_y ? 0.0f : 1.0f;
            const float verts[24] = {-1, -1, 0, tv, 1, -1, 1, tv, 1, 1, 1, bv, -1, -1, 0, tv, 1, 1, 1, bv, -1, 1, 0, bv};
            VkBuffer buf = VK_NULL_HANDLE;
            VmaAllocation ba = VK_NULL_HANDLE;
            const VkBufferCreateInfo bi{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                        .size = sizeof(verts),
                                        .usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT};
            const VmaAllocationCreateInfo ai{.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                                             .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST};
            EXPECT_EQ(vmaCreateBuffer(alloc, &bi, &ai, &buf, &ba, nullptr), VK_SUCCESS);
            void* p = nullptr;
            EXPECT_EQ(vmaMapMemory(alloc, ba, &p), VK_SUCCESS);
            std::memcpy(p, verts, sizeof(verts));
            EXPECT_EQ(vmaFlushAllocation(alloc, ba, 0, sizeof(verts)), VK_SUCCESS);
            vmaUnmapMemory(alloc, ba);
            return std::pair{buf, ba};
        };
        auto [q_norm, q_norm_a] = make_quad(false);
        auto [q_flip, q_flip_a] = make_quad(true);

        VkImage img = VK_NULL_HANDLE;
        VmaAllocation img_a = VK_NULL_HANDLE;
        const VkImageCreateInfo ici{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                    .imageType = VK_IMAGE_TYPE_2D,
                                    .format = VK_FORMAT_R8G8B8A8_UNORM,
                                    .extent = {kW, kH, 1},
                                    .mipLevels = 1,
                                    .arrayLayers = 1,
                                    .samples = VK_SAMPLE_COUNT_1_BIT,
                                    .tiling = VK_IMAGE_TILING_OPTIMAL,
                                    .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
        const VmaAllocationCreateInfo img_ai{.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        ASSERT_EQ(vmaCreateImage(alloc, &ici, &img_ai, &img, &img_a, nullptr), VK_SUCCESS);

        VkImageView view = VK_NULL_HANDLE;
        const VkImageViewCreateInfo ivci{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                         .image = img,
                                         .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                         .format = VK_FORMAT_R8G8B8A8_UNORM,
                                         .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        ASSERT_EQ(vkCreateImageView(dev, &ivci, nullptr, &view), VK_SUCCESS);

        VkBuffer rb = VK_NULL_HANDLE;
        VmaAllocation rb_a = VK_NULL_HANDLE;
        const VkBufferCreateInfo rbi{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                     .size = kW * kH * 4,
                                     .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        const VmaAllocationCreateInfo rbai{.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
                                           .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST};
        ASSERT_EQ(vmaCreateBuffer(alloc, &rbi, &rbai, &rb, &rb_a, nullptr), VK_SUCCESS);

        VkCommandPool pool = VK_NULL_HANDLE;
        const VkCommandPoolCreateInfo cpci{.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                           .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                                           .queueFamilyIndex = context.graphicsQueueFamily()};
        ASSERT_EQ(vkCreateCommandPool(dev, &cpci, nullptr, &pool), VK_SUCCESS);

        VulkanEnvironmentPass pass_n, pass_f;
        ASSERT_TRUE(pass_n.init(context, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, q_norm));
        ASSERT_TRUE(pass_f.init(context, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, q_flip));

        const VkRect2D rect{{6, 4}, {52, 56}};
        const auto render_with = [&](VulkanEnvironmentPass& pass, const VulkanEnvironmentParams& params) {
            pass.prepare(params, 0);
            EXPECT_TRUE(pass.hasTexture(0));
            VkCommandBuffer cb = VK_NULL_HANDLE;
            const VkCommandBufferAllocateInfo ai{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                                                 .commandPool = pool,
                                                 .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                                 .commandBufferCount = 1};
            EXPECT_EQ(vkAllocateCommandBuffers(dev, &ai, &cb), VK_SUCCESS);
            const VkCommandBufferBeginInfo bi{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                              .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
            EXPECT_EQ(vkBeginCommandBuffer(cb, &bi), VK_SUCCESS);
            cmdImageBarrier2(cb, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                             VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
                             VK_ACCESS_2_NONE, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
            const VkRenderingAttachmentInfo att{.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                                                .imageView = view,
                                                .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
                                                .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
            const VkRenderingInfo ri{.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                                     .renderArea = {{0, 0}, {kW, kH}},
                                     .layerCount = 1,
                                     .colorAttachmentCount = 1,
                                     .pColorAttachments = &att};
            vkCmdBeginRendering(cb, &ri);
            pass.record(cb, rect, params, 0);
            vkCmdEndRendering(cb);
            cmdImageBarrier2(cb, img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                             VK_ACCESS_2_TRANSFER_READ_BIT);
            const VkBufferImageCopy region{.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                           .imageExtent = {kW, kH, 1}};
            vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &region);
            EXPECT_EQ(vkEndCommandBuffer(cb), VK_SUCCESS);
            const VkSubmitInfo si{.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
            EXPECT_EQ(vkQueueSubmit(context.graphicsQueue(), 1, &si, VK_NULL_HANDLE), VK_SUCCESS);
            EXPECT_EQ(vkQueueWaitIdle(context.graphicsQueue()), VK_SUCCESS);
            vkFreeCommandBuffers(dev, pool, 1, &cb);
            void* p = nullptr;
            EXPECT_EQ(vmaMapMemory(alloc, rb_a, &p), VK_SUCCESS);
            EXPECT_EQ(vmaInvalidateAllocation(alloc, rb_a, 0, kW * kH * 4), VK_SUCCESS);
            std::vector<std::uint8_t> out(kW * kH * 4);
            std::memcpy(out.data(), p, out.size());
            vmaUnmapMemory(alloc, rb_a);
            return out;
        };

        auto make_snap = [](const std::uint64_t rev, const float s) {
            auto snap = std::make_shared<lfs::core::SkyboxSHSnapshot>();
            snap->degree = 3;
            snap->revision = rev;
            snap->coeffs[0] = 0.05f * s;
            snap->coeffs[1] = 0.10f;
            snap->coeffs[2] = 0.25f;
            snap->coeffs[3] = -0.35f * s;
            snap->coeffs[4] = 0.15f;
            snap->coeffs[5] = 0.45f;
            snap->coeffs[9] = 0.22f;
            snap->coeffs[16] = -0.18f;
            snap->coeffs[32] = 0.16f;
            snap->coeffs[36] = 0.14f;
            snap->coeffs[46] = -0.12f;
            return snap;
        };

        VulkanEnvironmentParams params;
        params.enabled = true;
        params.skybox_sh = make_snap(1, 1.0f);
        params.skybox_world_to_data = lfs::rendering::DATA_TO_VISUALIZER_WORLD_AXES;
        params.camera_to_world = glm::mat3(glm::rotate(glm::mat4(1.0f), 0.28f, glm::normalize(glm::vec3(0.4f, 0.7f, -0.3f))));
        params.rotation_radians = 0.35f;
        params.viewport_size = {static_cast<float>(rect.extent.width), static_cast<float>(rect.extent.height)};
        params.intrinsics = {40.0f, 40.0f, 24.0f, 20.0f};

        const auto px_n = render_with(pass_n, params);
        EXPECT_EQ(render_with(pass_f, params), px_n);

        const glm::mat3 eff = computeSkyboxEffectiveRotation(
            params.skybox_world_to_data, params.rotation_radians, params.camera_to_world);
        auto check_px = [&](const std::vector<std::uint8_t>& px, const int x, const int y) {
            const auto d = lfs::core::envmath::environmentWorldDirection(
                static_cast<float>(x), static_cast<float>(y), params.viewport_size.x, params.viewport_size.y, false,
                params.intrinsics.x, params.intrinsics.y, params.intrinsics.z, params.intrinsics.w, &eff[0][0], false);
            const auto exp = lfs::core::eval_skybox_sh_rgb(*params.skybox_sh, d.x, d.y, d.z);
            const size_t idx = (static_cast<size_t>(rect.offset.y + y) * kW + static_cast<size_t>(rect.offset.x + x)) * 4u;
            for (int c = 0; c < 3; ++c)
                EXPECT_NEAR(static_cast<float>(px[idx + c]) / 255.0f, std::clamp(exp[c], 0.0f, 1.0f), 2.0f / 255.0f);
            EXPECT_EQ(px[idx + 3], 255u);
        };
        for (int y = 0; y < static_cast<int>(rect.extent.height); y += 4)
            for (int x = 0; x < static_cast<int>(rect.extent.width); x += 4)
                check_px(px_n, x, y);

        params.skybox_sh = make_snap(2, -1.0f);
        const auto px_u = render_with(pass_n, params);
        EXPECT_NE(px_u, px_n);
        check_px(px_u, 26, 10);

        params.enabled = false;
        pass_n.prepare(params, 0);
        EXPECT_FALSE(pass_n.hasTexture(0));

        pass_n.shutdown();
        pass_f.shutdown();
        vkDestroyCommandPool(dev, pool, nullptr);
        vmaDestroyBuffer(alloc, rb, rb_a);
        vkDestroyImageView(dev, view, nullptr);
        vmaDestroyImage(alloc, img, img_a);
        vmaDestroyBuffer(alloc, q_norm, q_norm_a);
        vmaDestroyBuffer(alloc, q_flip, q_flip_a);
        context.shutdown();
    }

    TEST(StaleFrameGuardTest, DeferralsBelowBoundKeepCachedThenEscalateOnce) {
        StaleFrameGuard guard;
        EXPECT_TRUE(guard.canUseCachedFrame());
        EXPECT_FALSE(guard.takeRecoveryRequest());
        for (std::uint32_t attempt = 1; attempt < StaleFrameGuard::kMaxCachedDeferrals; ++attempt) {
            EXPECT_FALSE(guard.onDeferral()) << attempt;
            EXPECT_TRUE(guard.canUseCachedFrame()) << attempt;
            EXPECT_FALSE(guard.takeRecoveryRequest()) << attempt;
        }
        EXPECT_TRUE(guard.onDeferral());
        EXPECT_FALSE(guard.canUseCachedFrame());
        EXPECT_TRUE(guard.takeRecoveryRequest());
        EXPECT_FALSE(guard.takeRecoveryRequest());
        // Reimport/reset is not a successful publication. Failure after reset
        // must not restore the stale image or trigger another reset/WARN.
        for (int attempt = 0; attempt < 100; ++attempt) {
            EXPECT_FALSE(guard.onDeferral());
            EXPECT_FALSE(guard.canUseCachedFrame());
            EXPECT_FALSE(guard.takeRecoveryRequest());
        }
    }

    TEST(StaleFrameGuardTest, SuccessfulPublicationResetsTheWholeEpisode) {
        StaleFrameGuard guard;
        for (int episode = 0; episode < 2; ++episode) {
            for (std::uint32_t attempt = 1; attempt < StaleFrameGuard::kMaxCachedDeferrals; ++attempt) {
                EXPECT_FALSE(guard.onDeferral());
            }
            EXPECT_TRUE(guard.onDeferral());
            guard.onSuccess();
            EXPECT_TRUE(guard.canUseCachedFrame());
            EXPECT_FALSE(guard.takeRecoveryRequest());
        }
        // Success also clears a partially consumed budget.
        EXPECT_FALSE(guard.onDeferral());
        guard.onSuccess();
        for (std::uint32_t attempt = 1; attempt < StaleFrameGuard::kMaxCachedDeferrals; ++attempt) {
            EXPECT_FALSE(guard.onDeferral());
        }
        EXPECT_TRUE(guard.onDeferral());
    }

    namespace {
        std::unique_ptr<lfs::core::SplatData> makeTestSplat(const float x, const int sh_degree = 0) {
            using lfs::core::DataType;
            using lfs::core::Device;
            using lfs::core::Tensor;

            return std::make_unique<lfs::core::SplatData>(
                sh_degree,
                Tensor::from_vector({x, 0.0f, 2.0f}, {size_t{1}, size_t{3}}, Device::CPU),
                Tensor::from_vector({1.0f, 1.0f, 1.0f}, {size_t{1}, size_t{1}, size_t{3}}, Device::CPU),
                Tensor::zeros({size_t{1}, static_cast<size_t>((sh_degree + 1) * (sh_degree + 1) - 1), size_t{3}}, Device::CPU, DataType::Float32),
                Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{1}, size_t{3}}, Device::CPU),
                Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f}, {size_t{1}, size_t{4}}, Device::CPU),
                Tensor::from_vector({8.0f}, {size_t{1}, size_t{1}}, Device::CPU),
                1.0f);
        }

        std::unique_ptr<lfs::core::SplatData> makeTwoPointTestSplat(const float x0, const float x1) {
            using lfs::core::DataType;
            using lfs::core::Device;
            using lfs::core::Tensor;

            return std::make_unique<lfs::core::SplatData>(
                0,
                Tensor::from_vector({x0, 0.0f, 2.0f,
                                     x1, 0.0f, 2.0f},
                                    {size_t{2}, size_t{3}}, Device::CPU),
                Tensor::from_vector({1.0f, 1.0f, 1.0f,
                                     1.0f, 1.0f, 1.0f},
                                    {size_t{2}, size_t{1}, size_t{3}}, Device::CPU),
                Tensor::zeros({size_t{2}, size_t{0}, size_t{3}}, Device::CPU, DataType::Float32),
                Tensor::from_vector({0.0f, 0.0f, 0.0f,
                                     0.0f, 0.0f, 0.0f},
                                    {size_t{2}, size_t{3}}, Device::CPU),
                Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f,
                                     1.0f, 0.0f, 0.0f, 0.0f},
                                    {size_t{2}, size_t{4}}, Device::CPU),
                Tensor::from_vector({8.0f,
                                     8.0f},
                                    {size_t{2}, size_t{1}}, Device::CPU),
                1.0f);
        }
        std::shared_ptr<lfs::core::PointCloud> makeTestPointCloud() {
            using lfs::core::Device;
            using lfs::core::Tensor;

            auto means = Tensor::from_vector(
                {0.0f, 0.0f, 0.0f,
                 1.0f, 0.0f, 0.0f},
                {size_t{2}, size_t{3}},
                Device::CPU);
            auto colors = Tensor::from_vector(
                {1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f},
                {size_t{2}, size_t{3}},
                Device::CPU);
            return std::make_shared<lfs::core::PointCloud>(std::move(means), std::move(colors));
        }

        void expectVisualizerTranslationFromData(const glm::mat4& transform, const glm::vec3& data_translation) {
            const glm::vec3 expected =
                lfs::rendering::visualizerWorldPointFromDataWorld(data_translation);
            EXPECT_FLOAT_EQ(transform[3][0], expected.x);
            EXPECT_FLOAT_EQ(transform[3][1], expected.y);
            EXPECT_FLOAT_EQ(transform[3][2], expected.z);
        }

        void expectMat3Near(const glm::mat3& actual, const glm::mat3& expected, const float epsilon = 1e-5f) {
            for (int col = 0; col < 3; ++col) {
                for (int row = 0; row < 3; ++row) {
                    EXPECT_NEAR(actual[col][row], expected[col][row], epsilon);
                }
            }
        }

        void waitUntilResizeSettleReady(ViewportFrameLifecycleService& service) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (!service.resizeSettleReady() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            ASSERT_TRUE(service.resizeSettleReady());
        }

        void ensureCameraImageLoader() {
            static bool initialized = false;
            if (initialized) {
                return;
            }

            lfs::io::CacheLoader::getInstance(false);
            lfs::core::set_image_loader([](const lfs::core::ImageLoadParams& p) {
                return lfs::io::CacheLoader::getInstance().load_cached_image(
                    p.path,
                    {.resize_factor = p.resize_factor,
                     .max_width = p.max_width,
                     .cuda_stream = p.stream,
                     .output_uint8 = p.output_uint8,
                     .mask_grayscale = p.mask_grayscale});
            });
            initialized = true;
        }

        bool has_cuda_device() {
            return lfs::core::gpu_backend_available(lfs::core::GpuBackend::CUDA);
        }

        void writeU8Image(const std::filesystem::path& path,
                          const int width,
                          const int height,
                          const int channels,
                          std::vector<std::uint8_t> pixels,
                          const int jpeg_quality = 100) {
            if (pixels.size() != static_cast<std::size_t>(width) * height * channels) {
                throw std::invalid_argument("test image byte count does not match its shape");
            }
            auto image = lfs::core::Tensor::from_blob(
                             pixels.data(),
                             {static_cast<std::size_t>(height),
                              static_cast<std::size_t>(width),
                              static_cast<std::size_t>(channels)},
                             lfs::core::Device::CPU,
                             lfs::core::DataType::UInt8)
                             .clone();
            lfs::core::save_image_u8(path, std::move(image), jpeg_quality);
        }
    } // namespace

    class RenderingManagerEventsTest : public ::testing::Test {
    protected:
        void SetUp() override {
            lfs::event::EventBridge::instance().clear_all();
            services().clear();
        }

        void TearDown() override {
            services().clear();
            lfs::event::EventBridge::instance().clear_all();
        }
    };

    namespace {
        void addDatasetCameraWithImage(SceneManager& manager) {
            manager.changeContentType(SceneManager::ContentType::Dataset);
            auto& scene = manager.getScene();
            const auto group = scene.addCameraGroup("Cameras", scene.addGroup("Dataset"), 1);
            auto camera = std::make_shared<lfs::core::Camera>(
                lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
                lfs::core::Tensor::zeros({size_t{3}}, lfs::core::Device::CPU),
                100.0f, 100.0f, 32.0f, 32.0f,
                lfs::core::Tensor(), lfs::core::Tensor(), lfs::core::CameraModelType::PINHOLE,
                "source", std::filesystem::path("source.png"), std::filesystem::path{},
                64, 64, 1);
            scene.addCamera("source", group, std::move(camera));
        }
    } // namespace

    class GTComparisonAsyncTest : public RenderingManagerEventsTest {
    protected:
        void SetUp() override {
            RenderingManagerEventsTest::SetUp();
            int devices = 0;
            if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
                GTEST_SKIP() << "Requires CUDA";
#ifndef _WIN32
            if (!std::getenv("DISPLAY"))
                GTEST_SKIP() << "Requires a Vulkan display";
#endif
            window = std::make_unique<WindowManager>("GT comparison test", 128, 128);
            ASSERT_TRUE(window->init());
            scene = std::make_unique<SceneManager>();
            auto model = makeTestSplat(0.0f);
            const auto allocator = [this](lfs::core::TensorShape shape, size_t capacity,
                                          lfs::core::DataType dtype, std::string_view name) {
                auto tensor = makeGraphicsExternalTensor(*window->getGraphicsContext(), std::move(shape),
                                                         dtype, capacity, std::string(name).c_str());
                if (!tensor)
                    throw std::runtime_error(lfs::format_for_developer(tensor.error()));
                return std::move(*tensor);
            };
            const auto migrated = lfs::io::migrateSplatTensorsToAllocator(*model, allocator);
            ASSERT_TRUE(migrated) << migrated.error().format();
            scene->getScene().addSplat("Model", std::move(model));
            addDatasetCameraWithImage(*scene);
            scene->changeContentType(SceneManager::ContentType::SplatFiles);
            services().set(scene.get());
            manager = std::make_unique<RenderingManager>(manager_views);
            manager->retainVisibleViews({manager_views.activeView()});
            settings = manager->getSettings();
            settings.split_view_mode = SplitViewMode::GTComparison;
            settings.gt_comparison_mode = GTComparisonMode::Normal;
            settings.show_camera_frustums = false;
            manager->updateSettings(settings);
            viewport.frameBufferSize = {128, 128};
        }

        void TearDown() override {
            manager.reset();
            scene.reset();
            window.reset();
            RenderingManagerEventsTest::TearDown();
        }

        void render() {
            (void)manager->frameDemandLedger().plan(FrameClock::now());
            last = manager->renderFrame({.view = manager_views.activeView(),
                                         .viewport = viewport,
                                         .settings = settings,
                                         .scene_manager = scene.get(),
                                         .graphics_context = window->getGraphicsContext()});
        }

        void settle() {
            const auto deadline = FrameClock::now() + std::chrono::seconds(5);
            while ((manager->pollDirtyState() || !last.matches_viewport_extent) &&
                   FrameClock::now() < deadline) {
                render();
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            EXPECT_FALSE(manager->pollDirtyState()) << "GT readback must return to idle";
            EXPECT_TRUE(last.matches_viewport_extent);
        }

        void refreshReference() {
            // Manual redraws are the workaround, and provide an independent
            // settled reference for the image expected without further input.
            for (int i = 0; i < 3; ++i) {
                manager->markDirty(DirtyFlag::SPLIT_VIEW, FrameReason::SettingsChange);
                render();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
            }
            settle();
        }

        screen::ScreenService manager_views;
        std::unique_ptr<WindowManager> window;
        std::unique_ptr<SceneManager> scene;
        std::unique_ptr<RenderingManager> manager;
        Viewport viewport{128, 128};
        RenderSettings settings;
        ViewportFrameResult last;
    };

    TEST_F(GTComparisonAsyncTest, UninitializedTrainingSessionPublishesUnavailableCameraMetrics) {
        struct TrainerServiceGuard {
            TrainerManager manager;
            TrainerServiceGuard() { services().set(&manager); }
            ~TrainerServiceGuard() {
                app_store().camera_metrics.set(std::nullopt);
                services().set(static_cast<TrainerManager*>(nullptr));
                EXPECT_TRUE(manager.clearTrainer());
            }
        } trainer_service;

        trainer_service.manager.setTrainer(std::make_unique<lfs::training::Trainer>(scene->getScene()));
        ASSERT_NE(trainer_service.manager.getTrainer(), nullptr);
        EXPECT_FALSE(trainer_service.manager.getTrainer()->isInitialized());

        constexpr int camera_id = 17;
        manager->setCurrentCameraId(camera_id);
        settings.camera_metrics_mode = RenderSettings::CameraMetricsMode::PSNRSSIM;
        manager->updateSettings(settings);

        render();

        ASSERT_TRUE(last.rendered || last.image);
        const auto published = app_store().camera_metrics.get();
        ASSERT_TRUE(published.has_value());
        EXPECT_EQ(published->camera_id, camera_id);
        EXPECT_EQ(published->iteration, trainer_service.manager.getCurrentIteration());
        EXPECT_EQ(published->status, AppStore::CameraMetricsStatus::NeedsInitializedTrainingSession);
        EXPECT_EQ(published->psnr, 0.0f);
        EXPECT_FALSE(published->ssim.has_value());
    }

    TEST_F(GTComparisonAsyncTest, DepthModeCompletesWithoutFurtherInput) {
        refreshReference();
        ASSERT_TRUE(last.split_right_image);
        const auto normal = last.split_right_image->cpu().clone();
        settings.gt_comparison_mode = GTComparisonMode::Depth;
        manager->updateSettings(settings);
        render();
        EXPECT_TRUE(manager->pollDirtyState()) << "Pending depth readback needs a follow-up frame";
        settle();
        ASSERT_TRUE(last.split_right_image);
        const auto automatic = last.split_right_image->cpu().clone();
        refreshReference();
        ASSERT_TRUE(last.split_right_image);
        const auto expected = last.split_right_image->cpu();
        ASSERT_EQ(automatic.bytes(), expected.bytes());
        EXPECT_EQ(std::memcmp(automatic.data_ptr(), expected.data_ptr(), expected.bytes()), 0)
            << "Idle depth image differs from the same mode after manual redraw";
        EXPECT_NE(std::memcmp(normal.data_ptr(), expected.data_ptr(), expected.bytes()), 0);
    }

    TEST_F(GTComparisonAsyncTest, NormalResizeCompletesWithoutFurtherInput) {
        refreshReference();
        viewport.frameBufferSize = {192, 192};
        viewport.windowSize = {192, 192};
        manager->markDirty(DirtyFlag::VIEWPORT, FrameReason::SettingsChange);
        render();
        settle();
        ASSERT_TRUE(last.split_right_image);
        const auto automatic = last.split_right_image->cpu().clone();
        refreshReference();
        ASSERT_TRUE(last.split_right_image);
        const auto expected = last.split_right_image->cpu();
        ASSERT_EQ(automatic.bytes(), expected.bytes());
        EXPECT_EQ(std::memcmp(automatic.data_ptr(), expected.data_ptr(), expected.bytes()), 0);
    }

    // Fails if a capture while the resize settles returns the cached frame,
    // which lf.capture_viewport() reports as no image.
    TEST_F(GTComparisonAsyncTest, CaptureRightAfterResizeRendersAFrame) {
        for (const auto mode : {GTComparisonMode::RGB, GTComparisonMode::Normal}) {
            settings.gt_comparison_mode = mode;
            manager->updateSettings(settings);
            refreshReference();
            const int extent = viewport.frameBufferSize.x == 128 ? 192 : 128;
            viewport.frameBufferSize = {extent, extent};
            viewport.windowSize = {extent, extent};
            render(); // This interactive frame starts the resize settle window.
            const auto capture = manager->renderFrame({.view = manager_views.activeView(),
                                                       .viewport = viewport,
                                                       .settings = settings,
                                                       .scene_manager = scene.get(),
                                                       .graphics_context = window->getGraphicsContext(),
                                                       .deterministic_export = true});
            EXPECT_TRUE(capture.rendered) << "mode " << static_cast<int>(mode);
            EXPECT_TRUE(manager->captureViewportImage()) << "mode " << static_cast<int>(mode);
        }
    }

    TEST_F(GTComparisonAsyncTest, RgbAndOverlayRefreshKeepSettledPixelsAndIdle) {
        for (const auto mode : {GTComparisonMode::RGB, GTComparisonMode::Normal, GTComparisonMode::Depth}) {
            settings.gt_comparison_mode = mode;
            manager->updateSettings(settings);
            refreshReference();
            const auto generation = last.image_generation;
            const auto right = last.split_right_image;
            const auto right_generation = last.split_right_image_generation;
            manager->markDirty(DirtyFlag::OVERLAY, FrameReason::Overlay);
            render();
            EXPECT_FALSE(manager->pollDirtyState());
            EXPECT_EQ(last.image_generation, generation);
            const auto after = last.split_right_image;
            EXPECT_EQ(after, right);
            EXPECT_EQ(last.split_right_image_generation, right_generation);
        }
    }

    class SceneManagerRenderStateTest : public ::testing::Test {
    protected:
        void SetUp() override {
            lfs::event::EventBridge::instance().clear_all();
            services().clear();
            op::undoHistory().clear();
            UnifiedToolRegistry::instance().clearActiveTool();
        }

        void TearDown() override {
            // The crop commands activate the crop box tool in the process-wide registry; a
            // later input test would otherwise route its drags to the crop box.
            UnifiedToolRegistry::instance().clearActiveTool();
            op::undoHistory().clear();
            services().clear();
            lfs::event::EventBridge::instance().clear_all();
        }
    };

    TEST_F(RenderingManagerEventsTest, GTContentBoundsFollowDisplayedLetterboxAtReducedScale) {
        screen::ScreenService views;
        RenderingManager manager{views};
        const auto view = views.activeView();
        auto settings = manager.settingsForView(view);
        settings.split_view_mode = SplitViewMode::GTComparison;
        manager.updateSettings(settings);
        auto& state = manager.viewState(view);
        state.gt_composite_extent = {320, 180};
        state.gt_composite_rect = {20, 0, 279, 180};
        const auto bounds = manager.getContentBounds(view, {1281, 721});
        EXPECT_EQ(bounds.x, 80);
        EXPECT_EQ(bounds.x + bounds.width, 1197);
        EXPECT_EQ(bounds.y, 0);
        EXPECT_EQ(bounds.height, 721);
    }

    TEST(SplitViewServiceTest, ToggleGtComparisonRestoresPreviousProjectionMode) {
        SplitViewService service;
        RenderSettings settings;
        settings.equirectangular = true;

        const auto enable = service.toggleMode(settings, SplitViewMode::GTComparison);
        EXPECT_TRUE(enable.mode_changed);
        EXPECT_EQ(enable.previous_mode, SplitViewMode::Disabled);
        EXPECT_EQ(enable.current_mode, SplitViewMode::GTComparison);
        EXPECT_EQ(settings.split_view_mode, SplitViewMode::GTComparison);

        settings.equirectangular = false;

        const auto disable = service.toggleMode(settings, SplitViewMode::GTComparison);
        EXPECT_TRUE(disable.mode_changed);
        EXPECT_EQ(disable.previous_mode, SplitViewMode::GTComparison);
        EXPECT_EQ(disable.current_mode, SplitViewMode::Disabled);
        ASSERT_TRUE(disable.restore_equirectangular.has_value());
        EXPECT_TRUE(*disable.restore_equirectangular);
        EXPECT_TRUE(settings.equirectangular);
        EXPECT_EQ(settings.split_view_mode, SplitViewMode::Disabled);
    }

    TEST(GTComparisonCache, UInt8PreviewAccountingKeepsCurrentAndNeighbor) {
        constexpr std::size_t budget = 128ULL * 1024ULL * 1024ULL;
        const auto current = gt_comparison_detail::previewBytes({3840, 2160});
        const auto neighbor = gt_comparison_detail::previewBytes({3840, 2160});
        EXPECT_EQ(current, 3840ULL * 2160ULL * 3ULL);
        EXPECT_TRUE(gt_comparison_detail::prefetchFits(0, current, neighbor, budget));
        EXPECT_FALSE(gt_comparison_detail::prefetchFits(0, 80ULL, 40ULL, 100ULL));
    }

    TEST(GTComparisonCache, DisplayConversionMatchesFloatChwAndUInt8Hwc) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        constexpr std::size_t plane = 2 * 2;
        const std::array<std::uint8_t, 12> hwc_bytes{
            0, 255, 191,
            128, 64, 0,
            255, 128, 64,
            64, 0, 255};
        std::vector<float> float_chw_values(3 * plane);
        for (std::size_t pixel = 0; pixel < plane; ++pixel) {
            for (std::size_t channel = 0; channel < 3; ++channel) {
                float_chw_values[channel * plane + pixel] =
                    static_cast<float>(hwc_bytes[pixel * 3 + channel]) / 255.0f;
            }
        }
        const auto float_chw = std::make_shared<Tensor>(Tensor::from_vector(
            float_chw_values,
            {size_t{3}, size_t{2}, size_t{2}}, Device::CPU));
        const auto uint8_hwc = std::make_shared<Tensor>(Tensor::empty(
            {size_t{2}, size_t{2}, size_t{3}}, Device::CPU, DataType::UInt8));
        std::memcpy(uint8_hwc->ptr<std::uint8_t>(), hwc_bytes.data(), hwc_bytes.size());

        const auto float_preview = gt_comparison_detail::convertDisplayTensorToUInt8(float_chw);
        const auto uint8_preview = gt_comparison_detail::convertDisplayTensorToUInt8(uint8_hwc);
        ASSERT_TRUE(float_preview);
        ASSERT_TRUE(uint8_preview);
        ASSERT_EQ(float_preview->shape(), uint8_preview->shape());
        const auto* const float_preview_bytes = float_preview->ptr<std::uint8_t>();
        const auto* const uint8_preview_bytes = uint8_preview->ptr<std::uint8_t>();
        std::size_t first_mismatch = float_preview->bytes();
        for (std::size_t index = 0; index < float_preview->bytes(); ++index) {
            if (float_preview_bytes[index] != uint8_preview_bytes[index]) {
                first_mismatch = index;
                break;
            }
        }
        const auto float_value = first_mismatch < float_preview->bytes()
                                     ? float_preview_bytes[first_mismatch]
                                     : std::uint8_t{0};
        const auto uint8_value = first_mismatch < uint8_preview->bytes()
                                     ? uint8_preview_bytes[first_mismatch]
                                     : std::uint8_t{0};
        EXPECT_EQ(first_mismatch, float_preview->bytes())
            << "first mismatching index=" << first_mismatch
            << ", float byte=" << static_cast<unsigned int>(float_value)
            << ", uint8 byte=" << static_cast<unsigned int>(uint8_value);

        const auto uint8_chw = std::make_shared<Tensor>(Tensor::empty(
            {size_t{3}, size_t{2}, size_t{2}}, Device::CPU, DataType::UInt8));
        const std::array<std::uint8_t, 12> chw_bytes{
            0, 128, 255, 64,
            255, 64, 128, 0,
            191, 0, 64, 255};
        std::memcpy(uint8_chw->ptr<std::uint8_t>(), chw_bytes.data(), chw_bytes.size());
        const auto uint8_chw_preview = gt_comparison_detail::convertDisplayTensorToUInt8(uint8_chw);
        ASSERT_EQ(uint8_chw_preview.get(), uint8_chw.get());
        EXPECT_EQ(std::memcmp(uint8_chw_preview->ptr<std::uint8_t>(),
                              chw_bytes.data(),
                              chw_bytes.size()),
                  0);
    }

    TEST(GTComparisonCache, DisplayConversionCopiesCudaUInt8ChwToCpu) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        const std::array<std::uint8_t, 12> chw_bytes{
            0, 128, 255, 64,
            255, 64, 128, 0,
            191, 0, 64, 255};
        auto cpu_uint8_chw = std::make_shared<Tensor>(Tensor::empty(
            {size_t{3}, size_t{2}, size_t{2}}, Device::CPU, DataType::UInt8));
        std::memcpy(cpu_uint8_chw->ptr<std::uint8_t>(), chw_bytes.data(), chw_bytes.size());
        const auto cuda_uint8_chw = std::make_shared<Tensor>(cpu_uint8_chw->cuda());

        const auto preview = gt_comparison_detail::convertDisplayTensorToUInt8(cuda_uint8_chw);
        ASSERT_TRUE(preview);
        EXPECT_EQ(preview->device(), Device::CPU);
        EXPECT_NE(preview.get(), cuda_uint8_chw.get());
        EXPECT_EQ(std::memcmp(preview->ptr<std::uint8_t>(), chw_bytes.data(), chw_bytes.size()), 0);
    }

    TEST(GTComparisonCache, RightImageGenerationUsesFrameGenerationForRecycledTarget) {
        constexpr glm::ivec2 size{640, 480};
        constexpr auto stable_bit = gt_comparison_detail::SPLIT_RIGHT_GENERATION_BIT;
        const int recycled_address = 1;
        const int held_display = 2;
        std::uint64_t generation = 7;

        gt_comparison_detail::updateSplitImageGeneration(
            &recycled_address, size, nullptr, size, 11, generation);
        EXPECT_EQ(generation, 11U);
        // A new ordinary tensor may reuse the same address; it still carries
        // the current frame generation and must not inherit the old upload key.
        gt_comparison_detail::updateSplitImageGeneration(
            &recycled_address, size, nullptr, size, 12, generation);
        EXPECT_EQ(generation, 12U);
        gt_comparison_detail::updateSplitImageGeneration(
            &held_display, size, &held_display, size, 13, generation);
        EXPECT_EQ(generation, 12U | stable_bit);
        gt_comparison_detail::updateSplitImageGeneration(
            &held_display, {800, 600}, &held_display, size, 14, generation);
        EXPECT_EQ(generation, 14U);
    }

    TEST(SceneCameraTraining, UnknownUidIsEnabled) {
        const lfs::core::Scene scene;
        EXPECT_TRUE(scene.isCameraTrainingEnabled(123456));
    }

    TEST(SplitViewServiceTest, UpdateInfoClearsStaleSplitViewLabels) {
        SplitViewService service;

        FrameResources active_resources;
        active_resources.split_view_executed = true;
        active_resources.split_info = {.enabled = true, .left_name = "Left", .right_name = "Right"};
        service.updateInfo(active_resources);

        const auto active_info = service.getInfo();
        EXPECT_TRUE(active_info.enabled);
        EXPECT_EQ(active_info.left_name, "Left");
        EXPECT_EQ(active_info.right_name, "Right");

        FrameResources idle_resources;
        service.updateInfo(idle_resources);

        const auto idle_info = service.getInfo();
        EXPECT_FALSE(idle_info.enabled);
        EXPECT_TRUE(idle_info.left_name.empty());
        EXPECT_TRUE(idle_info.right_name.empty());
    }

    TEST(GTComparisonTest, LossHeatmapIsBlackForMatchingPixelsAndHighlightsLargerErrors) {
        const glm::vec3 ground_truth(0.4f, 0.5f, 0.6f);
        const glm::vec3 matching = gtLossHeatmapColor(ground_truth, ground_truth);
        const glm::vec3 small_error = gtLossHeatmapColor(
            ground_truth, ground_truth + glm::vec3(0.01f));
        const glm::vec3 large_error = gtLossHeatmapColor(
            ground_truth, ground_truth + glm::vec3(0.5f));

        EXPECT_EQ(matching, glm::vec3(0.0f));
        EXPECT_GT(small_error.r + small_error.g + small_error.b, 0.0f);
        EXPECT_GT(large_error.r + large_error.g + large_error.b,
                  small_error.r + small_error.g + small_error.b);
    }

    TEST(GTComparisonTest, LossModeSurvivesSettingsSanitization) {
        RenderSettings settings;
        settings.gt_comparison_mode = GTComparisonMode::Loss;

        sanitizeGTComparisonSettings(settings);

        EXPECT_EQ(settings.gt_comparison_mode, GTComparisonMode::Loss);
    }

    TEST_F(RenderingManagerEventsTest, LossModeDoesNotExposeDraggableDivider) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto settings = manager.getSettings();
        settings.split_view_mode = SplitViewMode::GTComparison;
        settings.gt_comparison_mode = GTComparisonMode::RGB;
        manager.updateSettings(settings);
        ASSERT_TRUE(manager.getSplitDividerScreenX(manager.activeViewId(), {10.0f, 20.0f}, {800.0f, 600.0f}).has_value());

        settings.gt_comparison_mode = GTComparisonMode::Loss;
        manager.updateSettings(settings);

        EXPECT_FALSE(manager.getSplitDividerScreenX(manager.activeViewId(), {10.0f, 20.0f}, {800.0f, 600.0f}).has_value());
    }

    TEST(SplitViewServiceTest, SceneClearedDisablesSplitViewAndResetsOffset) {
        SplitViewService service;
        RenderSettings settings;
        settings.split_view_mode = SplitViewMode::NodeComparison;
        settings.split_view_offset = 3;
        settings.split_view_left_node_id = 11;
        settings.split_view_right_node_id = 22;

        const auto result = service.handleSceneCleared(settings);

        EXPECT_TRUE(result.mode_changed);
        EXPECT_EQ(settings.split_view_mode, SplitViewMode::Disabled);
        EXPECT_EQ(settings.split_view_offset, 0);
        EXPECT_FALSE(settings.split_view_left_node_id.has_value());
        EXPECT_FALSE(settings.split_view_right_node_id.has_value());
    }

    TEST(RenderingRefactorServices, ViewerPanelResolverRoutesDividerAndArtifactSlots) {
        screen::ScreenService views;
        RenderingManager manager{views};
        const auto view = views.activeView();
        Viewport primary(800, 400);
        const glm::vec2 origin{10.0f, 20.0f};
        const glm::vec2 size{800.0f, 400.0f};

        auto settings = manager.getSettings();
        settings.split_position = 0.25f;
        settings.split_view_offset = 7;
        settings.split_view_mode = SplitViewMode::NodeComparison;
        settings.split_view_left_node_id = 11;
        settings.split_view_right_node_id = 22;
        manager.updateSettings(settings);

        const auto left = std::as_const(manager).resolveViewerPanel(
            view, primary, origin, size, origin + glm::vec2(199.0f, 100.0f));
        const auto right = std::as_const(manager).resolveViewerPanel(
            view, primary, origin, size, origin + glm::vec2(200.0f, 100.0f));
        ASSERT_TRUE(left);
        ASSERT_TRUE(right);
        EXPECT_EQ(left->panel, SplitViewPanelId::Left);
        EXPECT_EQ(left->depth_slot, RenderingManager::ViewerArtifactSlot::SplitLeft);
        EXPECT_EQ(left->content_node_id, 11);
        EXPECT_EQ(right->panel, SplitViewPanelId::Right);
        EXPECT_EQ(right->depth_slot, RenderingManager::ViewerArtifactSlot::SplitRight);
        EXPECT_EQ(right->content_node_id, 22);
        EXPECT_EQ(left->viewport, &primary);
        EXPECT_EQ(right->viewport, &primary);
        EXPECT_EQ(left->width, size.x);
        EXPECT_EQ(right->width, size.x);

        auto mutable_right = manager.resolveViewerPanel(
            view, primary, origin, size, origin + glm::vec2(200.0f, 100.0f));
        ASSERT_TRUE(mutable_right);
        EXPECT_EQ(mutable_right->panel, right->panel);
        EXPECT_EQ(mutable_right->depth_slot, right->depth_slot);
        EXPECT_EQ(mutable_right->content_node_id, right->content_node_id);
        EXPECT_EQ(mutable_right->viewport, &primary);
    }

    TEST(RenderingRefactorServices, ViewerPanelResolverKeepsIndependentAndWipeOwnershipDistinct) {
        screen::ScreenService views;
        RenderingManager manager{views};
        const auto view = views.activeView();
        Viewport primary(800, 400);
        const glm::vec2 origin{10.0f, 20.0f};
        const glm::vec2 size{800.0f, 400.0f};
        const glm::vec2 right_of_divider{210.0f, 120.0f};
        auto settings = manager.getSettings();
        settings.split_view_mode = SplitViewMode::IndependentDual;
        settings.split_position = 0.25f;
        settings.split_view_offset = 9;
        manager.updateSettings(settings);

        const auto independent_right =
            std::as_const(manager).resolveViewerPanel(view, primary, origin, size, right_of_divider);
        ASSERT_TRUE(independent_right);
        EXPECT_EQ(independent_right->panel, SplitViewPanelId::Right);
        EXPECT_EQ(independent_right->camera_panel, SplitViewPanelId::Right);
        EXPECT_EQ(independent_right->viewport, &manager.projectSecondaryViewport(view));
        EXPECT_EQ(independent_right->x, 210.0f);
        EXPECT_EQ(independent_right->width, 600.0f);
        EXPECT_EQ(independent_right->depth_slot, RenderingManager::ViewerArtifactSlot::SplitRight);

        RenderingManager::IndependentSplitOverrides overrides;
        overrides.wipe = true;
        manager.setIndependentPanelOverrides(std::move(overrides), view);
        const auto wipe_right =
            std::as_const(manager).resolveViewerPanel(view, primary, origin, size, right_of_divider);
        ASSERT_TRUE(wipe_right);
        EXPECT_EQ(wipe_right->panel, SplitViewPanelId::Right);
        EXPECT_EQ(wipe_right->camera_panel, SplitViewPanelId::Left);
        EXPECT_EQ(wipe_right->viewport, &primary);
        EXPECT_EQ(wipe_right->x, 10.0f);
        EXPECT_EQ(wipe_right->width, 800.0f);
        EXPECT_EQ(wipe_right->depth_slot, RenderingManager::ViewerArtifactSlot::SplitRight);
    }

    TEST(RenderingRefactorServices, ViewerPanelResolverMarksGtReferenceHalfUnavailable) {
        screen::ScreenService views;
        RenderingManager manager{views};
        const auto view = views.activeView();
        Viewport primary(800, 400);
        auto settings = manager.getSettings();
        settings.split_view_mode = SplitViewMode::GTComparison;
        settings.split_position = 0.4f;
        settings.split_view_offset = 13;
        manager.updateSettings(settings);
        auto& state = manager.viewState(view);
        state.gt_guide_camera = GTPresentedView{
            .camera = GTRenderCamera{
                .rotation = glm::mat3(0.0f, 1.0f, 0.0f,
                                      -1.0f, 0.0f, 0.0f,
                                      0.0f, 0.0f, 1.0f),
                .translation = {2.0f, 3.0f, 4.0f},
                .intrinsics = lfs::rendering::CameraIntrinsics{
                    .focal_x = 700.0f,
                    .focal_y = 710.0f,
                    .center_x = 301.0f,
                    .center_y = 199.0f,
                },
                .equirectangular = false,
            },
            .size = {640, 480},
        };
        state.vulkan_gt_comparison_content_size_ = {640, 480};

        // 640x480 inside 800x400 letterboxes to about x=133, width=533, so the 40% divider lies near 346.
        const auto outside = std::as_const(manager).resolveViewerPanel(
            view, primary, {0.0f, 0.0f}, {800.0f, 400.0f}, glm::vec2(130.0f, 200.0f));
        const auto reference = std::as_const(manager).resolveViewerPanel(
            view, primary, {0.0f, 0.0f}, {800.0f, 400.0f}, glm::vec2(343.0f, 200.0f));
        const auto rendered = std::as_const(manager).resolveViewerPanel(
            view, primary, {0.0f, 0.0f}, {800.0f, 400.0f}, glm::vec2(349.0f, 200.0f));
        EXPECT_FALSE(outside.has_value());
        ASSERT_TRUE(reference);
        ASSERT_TRUE(rendered);
        EXPECT_NEAR(reference->x, 133.0f, 1.0f);
        EXPECT_NEAR(reference->width, 533.0f, 1.0f);
        EXPECT_EQ(reference->panel, SplitViewPanelId::Left);
        EXPECT_EQ(reference->depth_slot, RenderingManager::ViewerArtifactSlot::None);
        EXPECT_EQ(rendered->panel, SplitViewPanelId::Right);
        EXPECT_EQ(rendered->depth_slot, RenderingManager::ViewerArtifactSlot::SplitRight);
        ASSERT_TRUE(rendered->sampling_frame.has_value());
        EXPECT_EQ(rendered->sampling_frame->size, glm::ivec2(640, 480));
        EXPECT_EQ(rendered->sampling_frame->translation, glm::vec3(2.0f, 3.0f, 4.0f));
        ASSERT_TRUE(rendered->sampling_frame->intrinsics_override.has_value());
        EXPECT_FLOAT_EQ(rendered->sampling_frame->intrinsics_override->focal_x, 700.0f);
        EXPECT_FLOAT_EQ(rendered->sampling_frame->intrinsics_override->focal_y, 710.0f);
        EXPECT_FLOAT_EQ(rendered->sampling_frame->intrinsics_override->center_x, 301.0f);
        EXPECT_FLOAT_EQ(rendered->sampling_frame->intrinsics_override->center_y, 199.0f);
    }
    TEST(SplitViewServiceTest, GtRenderCameraUsesVisualizerCameraAxesAndNormalizedSceneRotation) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        Camera camera(
            Tensor::from_vector(
                {1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f,
                 0.0f, 0.0f, 1.0f},
                {size_t{3}, size_t{3}},
                Device::CPU),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{3}}, Device::CPU),
            500.0f,
            600.0f,
            320.0f,
            240.0f,
            Tensor(),
            Tensor(),
            CameraModelType::PINHOLE,
            "test.png",
            {},
            {},
            640,
            480,
            7);

        glm::mat4 scene_transform(1.0f);
        scene_transform = glm::translate(scene_transform, glm::vec3(1.0f, 2.0f, 3.0f));
        scene_transform = glm::scale(scene_transform, glm::vec3(2.0f, 3.0f, 4.0f));

        const auto render_camera =
            detail::buildGTRenderCamera(camera, {1280, 960}, scene_transform);
        ASSERT_TRUE(render_camera.has_value());

        expectMat3Near(
            render_camera->rotation,
            lfs::rendering::DATA_TO_VISUALIZER_CAMERA_AXES);
        EXPECT_EQ(render_camera->translation, glm::vec3(1.0f, 2.0f, 3.0f));
        ASSERT_TRUE(render_camera->intrinsics.has_value());
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_x, 1000.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_y, 1200.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->center_x, 640.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->center_y, 480.0f);
        EXPECT_FALSE(render_camera->equirectangular);
    }

    TEST(SplitCaptureCompositorTest, LossCaptureKeepsHeatmapWithoutDivider) {
        using lfs::core::Device;
        using lfs::core::Tensor;
        VulkanSplitViewParams params;
        params.enabled = true;
        params.loss_visualization = true;
        params.content_rect = {0, 0, 16, 12};
        params.left.image = std::make_shared<Tensor>(Tensor::zeros({3, 12, 16}, Device::CPU));
        params.right.image = std::make_shared<Tensor>(Tensor::full({3, 12, 16}, 0.25f, Device::CPU));
        const auto expected = gtLossHeatmapColor(glm::vec3(0.0f), glm::vec3(0.25f));
        for (const bool exact : {false, true}) {
            params.exact_texel_sampling = exact;
            const auto capture = composeSplitCaptureCpu(params, {16, 12});
            ASSERT_TRUE(capture && capture->is_valid());
            const auto pixels = capture->to_vector();
            for (int channel = 0; channel < 3; ++channel)
                for (int pixel = 0; pixel < 16 * 12; ++pixel)
                    EXPECT_NEAR(pixels[channel * 16 * 12 + pixel], expected[channel], 1e-6f);
        }
    }

    TEST(SplitViewServiceTest, ActualSizeCropCentersAndClampsInIntegerPixels) {
        const auto centered =
            detail::centerGTComparisonCrop({8192, 6144}, {3840, 2160});
        EXPECT_EQ(centered.origin, glm::ivec2(2176, 1992));
        EXPECT_EQ(centered.extent, glm::ivec2(3840, 2160));

        const auto clamped =
            detail::clampGTComparisonCrop({8192, 6144}, {3840, 2160}, {-20, 9000});
        EXPECT_EQ(clamped.origin, glm::ivec2(0, 3984));
        EXPECT_EQ(clamped.extent, glm::ivec2(3840, 2160));

        const auto letterboxed =
            detail::centerGTComparisonCrop({1000, 3000}, {2000, 1000});
        EXPECT_EQ(letterboxed.origin, glm::ivec2(0, 1000));
        EXPECT_EQ(letterboxed.extent, glm::ivec2(1000, 1000));

        const auto resized =
            detail::centerGTComparisonCrop({8192, 6144}, {2560, 1440});
        EXPECT_EQ(resized.origin, glm::ivec2(2816, 2352));
        EXPECT_EQ(resized.extent, glm::ivec2(2560, 1440));

        const auto smaller_than_viewport =
            detail::centerGTComparisonCrop({1000, 800}, {2000, 1000});
        EXPECT_EQ(smaller_than_viewport.origin, glm::ivec2(0, 0));
        EXPECT_EQ(smaller_than_viewport.extent, glm::ivec2(1000, 800));
    }

    TEST(SplitViewServiceTest, ActualSizeCropFromCenterGrowsShrinksAndClamps) {
        const auto grown = detail::cropGTComparisonFromCenter(
            {8192, 6144}, {2560, 1440}, {3960.0, 2540.0});
        EXPECT_EQ(grown.origin, glm::ivec2(2680, 1820));
        EXPECT_EQ(grown.extent, glm::ivec2(2560, 1440));

        const auto shrunk = detail::cropGTComparisonFromCenter(
            {8192, 6144}, {1280, 720}, {3960.0, 2540.0});
        EXPECT_EQ(shrunk.origin, glm::ivec2(3320, 2180));
        EXPECT_EQ(shrunk.extent, glm::ivec2(1280, 720));

        const auto odd = detail::cropGTComparisonFromCenter(
            {101, 101}, {4, 6}, {12.5, 22.5});
        EXPECT_EQ(odd.origin, glm::ivec2(11, 20));
        EXPECT_EQ(odd.extent, glm::ivec2(4, 6));

        const auto one_axis_letterboxed =
            detail::cropGTComparisonFromCenter(
                {1000, 3000}, {2000, 1500}, {500.0, 1500.0});
        EXPECT_EQ(one_axis_letterboxed.origin, glm::ivec2(0, 750));
        EXPECT_EQ(one_axis_letterboxed.extent, glm::ivec2(1000, 1500));

        const auto edge_clamped = detail::cropGTComparisonFromCenter(
            {8192, 6144}, {3840, 2160}, {7232.0, 5604.0});
        EXPECT_EQ(edge_clamped.origin, glm::ivec2(4352, 3984));
        EXPECT_EQ(edge_clamped.extent, glm::ivec2(3840, 2160));

        const auto hidpi = detail::cropGTComparisonFromCenter(
            {8192, 6144}, {3001, 1501}, {3500.0, 2400.0});
        EXPECT_EQ(hidpi.origin, glm::ivec2(2000, 1650));
        EXPECT_EQ(hidpi.extent, glm::ivec2(3001, 1501));

        const auto centered = detail::cropGTComparisonFromCenter(
            {8192, 6144}, {2560, 1440}, {4096.0, 3072.0});
        EXPECT_EQ(centered.origin, glm::ivec2(2816, 2352));
        EXPECT_EQ(centered.extent, glm::ivec2(2560, 1440));
    }

    TEST(SplitViewServiceTest, ActualSizeGeometryUsesPhysicalEdgesAndOneRoundedDrag) {
        const glm::ivec2 physical_extent{2001, 1001};
        const glm::ivec2 logical_extent{1000, 500};
        const auto physical_rect =
            detail::centeredGTComparisonContentRect(physical_extent, {1000, 800});
        EXPECT_EQ(physical_rect, glm::ivec4(500, 100, 1000, 800));

        const auto logical_rect = detail::physicalToLogicalContentRect(
            physical_rect, physical_extent, logical_extent);
        EXPECT_NEAR(logical_rect.x, 500.0 * 1000.0 / 2001.0, 1.0e-4);
        EXPECT_NEAR(logical_rect.y, 100.0 * 500.0 / 1001.0, 1.0e-4);
        EXPECT_NEAR(logical_rect.z, 1000.0 * 1000.0 / 2001.0, 1.0e-4);
        EXPECT_NEAR(logical_rect.w, 800.0 * 500.0 / 1001.0, 1.0e-4);

        EXPECT_EQ(splitViewDividerPixel(200, 0.25f), 50);
        EXPECT_EQ(splitViewDividerPixel(200, 0.5f), 100);
        EXPECT_EQ(splitViewDividerPixel(200, 0.75f), 150);

        for (const double ratio : {1.0, 1.25, 1.5, 2.0}) {
            // A physical drag of 20 pixels arrives identically at all ratios.
            const glm::dvec2 window_drag = glm::dvec2(20.0, -12.0) / ratio;
            EXPECT_EQ(detail::roundedPhysicalDrag(window_drag * ratio), glm::ivec2(20, -12));
        }
    }

    TEST(SplitViewServiceTest, ActualSizeSupportsPerspectiveCameraModelsOnly) {
        using lfs::core::CameraModelType;

        EXPECT_TRUE(detail::isGTComparisonActualSizeCameraModelSupported(
            CameraModelType::PINHOLE));
        EXPECT_TRUE(detail::isGTComparisonActualSizeCameraModelSupported(
            CameraModelType::FISHEYE));
        EXPECT_TRUE(detail::isGTComparisonActualSizeCameraModelSupported(
            CameraModelType::THIN_PRISM_FISHEYE));
        EXPECT_FALSE(detail::isGTComparisonActualSizeCameraModelSupported(
            CameraModelType::ORTHO));
        EXPECT_FALSE(detail::isGTComparisonActualSizeCameraModelSupported(
            CameraModelType::EQUIRECTANGULAR));
    }

    TEST(GTComparisonCropTest, OddEvenResizeCyclesPreserveUnroundedCenterAndPanReanchors) {
        const glm::ivec2 full{8193, 4321};
        const glm::dvec2 center{4021.5, 2140.5};
        const auto original = detail::cropGTComparisonFromCenter(full, {1001, 701}, center);
        for (int i = 0; i < 1000; ++i) {
            for (const auto size : {glm::ivec2(1000, 700), glm::ivec2(1002, 702), glm::ivec2(9000, 5000), glm::ivec2(1001, 701)}) {
                const auto crop = detail::cropGTComparisonFromCenter(full, size, center);
                EXPECT_TRUE(detail::isGTComparisonCropValidForViewport(full, size, crop));
            }
            EXPECT_EQ(detail::cropGTComparisonFromCenter(full, {1001, 701}, center), original);
        }
        const auto displayed = detail::cropGTComparisonFromCenter(full, {1000, 700}, center);
        const glm::dvec2 panned_center = glm::dvec2(displayed.origin - glm::ivec2(15, -9)) + glm::dvec2(displayed.extent) * 0.5;
        const auto panned = detail::cropGTComparisonFromCenter(full, displayed.extent, panned_center);
        EXPECT_EQ(panned.origin, displayed.origin - glm::ivec2(15, -9));
        EXPECT_EQ(detail::cropGTComparisonFromCenter(full, {1000, 700}, panned_center), panned);
    }

    TEST(GTComparisonSettingsTest, UnsupportedViewProjectionsClearNativeRequestPermanently) {
        for (const bool orthographic : {false, true}) {
            screen::ScreenService views;
            const auto id = views.activeView();
            ASSERT_TRUE(views.editViewSettings(id, [&](auto& s) {
                s.gt_comparison_actual_size = true;
                s.orthographic = orthographic;
                s.equirectangular = !orthographic;
            }));
            EXPECT_FALSE(views.viewSettings(id)->gt_comparison_actual_size);
            EXPECT_FALSE(gtComparisonActualSizeEligible(*views.viewSettings(id)));
            ASSERT_TRUE(views.editViewSettings(id, [](auto& s) { s.orthographic = false; s.equirectangular = false; }));
            EXPECT_TRUE(gtComparisonActualSizeEligible(*views.viewSettings(id)));
            EXPECT_FALSE(views.viewSettings(id)->gt_comparison_actual_size);
        }
    }

    TEST(ViewportRequestBuilderTest, PointCloudProjectionUsesCropIntrinsicsAndPreservesClipOrientation) {
        lfs::rendering::PointCloudRenderRequest frame;
        frame.frame_view.size = {319, 241};
        frame.frame_view.intrinsics_override = lfs::rendering::CameraIntrinsics{
            .focal_x = 501.0f,
            .focal_y = 603.0f,
            .center_x = 117.25f,
            .center_y = 151.75f};
        const auto request = buildPointSceneRequest(frame, RenderSettings{});
        EXPECT_FLOAT_EQ(request.focal_y, 603.0f);
        for (const auto point : {glm::vec3(0.0f, 0.0f, -2.0f), glm::vec3(0.1f, -0.15f, -2.0f)}) {
            const auto world = glm::inverse(frame.frame_view.getViewMatrix()) * glm::vec4(point, 1.0f);
            const auto clip = request.view_projection * world;
            const glm::vec2 pixel = (glm::vec2(clip) / clip.w + 1.0f) * glm::vec2(frame.frame_view.size) * 0.5f;
            EXPECT_NEAR(pixel.x, 501.0f * point.x / -point.z + 117.25f, 1.0e-4f);
            EXPECT_NEAR(pixel.y, -603.0f * point.y / -point.z + 151.75f, 1.0e-4f);
        }
    }

    TEST(SplitViewServiceTest, ActualSizeCropPreservesFocalLengthAndOffsetsPrincipalPoint) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        Camera camera(
            Tensor::from_vector(
                {1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f,
                 0.0f, 0.0f, 1.0f},
                {size_t{3}, size_t{3}},
                Device::CPU),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{3}}, Device::CPU),
            500.0f,
            600.0f,
            320.0f,
            240.0f,
            Tensor(),
            Tensor(),
            CameraModelType::PINHOLE,
            "test.png",
            {},
            {},
            640,
            480,
            8);

        const auto render_camera = detail::buildGTRenderCamera(
            camera,
            {320, 240},
            glm::mat4(1.0f),
            detail::GTComparisonPixelRegion{
                .origin = {100, 50},
                .full_extent = {640, 480}});
        ASSERT_TRUE(render_camera);
        ASSERT_TRUE(render_camera->intrinsics);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_x, 500.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_y, 600.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->center_x, 220.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->center_y, 190.0f);
    }

    class PointCloudPixelTest : public ::testing::TestWithParam<core::GpuBackend> {
    protected:
        void SetUp() override {
            if (!core::gpu_backend_available(GetParam()))
                GTEST_SKIP() << core::gpu_backend_name(GetParam()) << " device required";
            scope.emplace(GetParam());
        }
        std::optional<core::GpuBackendScope> scope;
    };
    INSTANTIATE_TEST_SUITE_P(Backends, PointCloudPixelTest,
                             ::testing::Values(core::GpuBackend::CUDA, core::GpuBackend::Vulkan, core::GpuBackend::Metal),
                             [](const auto& info) { return std::string(core::gpu_backend_name(info.param)); });

    TEST_P(PointCloudPixelTest, DiskRadiusFollowsSizeUpToTheLimit) {
        using lfs::core::Device;
        using lfs::core::Tensor;
        // One point projected to the middle of pixel (80, 60) at depth 2 with a focal length of 100 pixels.
        const lfs::core::PointCloud point(
            Tensor::from_vector({0.0f, 0.0f, -2.0f}, {size_t{1}, size_t{3}}, Device::CPU),
            Tensor::from_vector({1.0f, 1.0f, 1.0f}, {size_t{1}, size_t{3}}, Device::CPU));
        auto engine = lfs::rendering::RenderingEngine::create();
        ASSERT_TRUE(engine->initialize());
        const std::array<std::pair<float, int>, 4> disks{{{0.001f, 0}, {0.011f, 1}, {0.05f, 3}, {10.0f, 32}}};
        for (const auto& [voxel_size, radius] : disks) {
            SCOPED_TRACE(voxel_size);
            lfs::rendering::PointCloudRenderRequest request;
            request.frame_view.size = {160, 120};
            request.frame_view.intrinsics_override = lfs::rendering::CameraIntrinsics{
                .focal_x = 100.0f,
                .focal_y = 100.0f,
                .center_x = 80.5f,
                .center_y = 60.5f};
            request.render.voxel_size = voxel_size;
            auto rendered = engine->renderPointCloudImage(point, request);
            ASSERT_TRUE(rendered) << rendered.error();
            const auto pixels = rendered->image->cpu().contiguous().to_vector();
            for (int y = 0; y < 120; ++y)
                for (int x = 0; x < 160; ++x) {
                    const int dx = x - 80, dy = y - 60;
                    ASSERT_EQ(pixels[y * 160 + x] > 0.5f, dx * dx + dy * dy <= radius * radius) << x << "," << y;
                }
        }
    }

    TEST(PointCloudRasterCudaTest, PointsOnPixelEdgesKeepTheirSpacing) {
        if (!has_cuda_device())
            GTEST_SKIP() << "CUDA device required";
        using lfs::core::Device;
        using lfs::core::Tensor;
        const core::GpuBackendScope scope(core::GpuBackend::CUDA);
        // Powers of two, so the points project exactly onto the edges between pixels.
        std::vector<float> positions;
        for (int i = 0; i < 8; ++i)
            positions.insert(positions.end(), {static_cast<float>(i) / 64.0f, 0.0f, -1.0f});
        const lfs::core::PointCloud points(
            Tensor::from_vector(positions, {size_t{8}, size_t{3}}, Device::CPU),
            Tensor::ones({size_t{8}, size_t{3}}, Device::CPU));
        auto engine = lfs::rendering::RenderingEngine::create();
        ASSERT_TRUE(engine->initialize());
        lfs::rendering::PointCloudRenderRequest request;
        request.frame_view.size = {64, 64};
        request.frame_view.intrinsics_override = lfs::rendering::CameraIntrinsics{
            .focal_x = 64.0f,
            .focal_y = 64.0f,
            .center_x = 32.0f,
            .center_y = 32.0f};
        request.render.voxel_size = 0.001f;
        auto rendered = engine->renderPointCloudImage(points, request);
        ASSERT_TRUE(rendered) << rendered.error();
        const auto pixels = rendered->image->cpu().contiguous().to_vector();
        for (int x = 0; x < 64; ++x)
            EXPECT_EQ(pixels[32 * 64 + x] > 0.5f, x >= 32 && x < 40) << x;
    }

    TEST_P(PointCloudPixelTest, ActualSizeRenderMatchesFitCropAndPanPixels) {
        using lfs::core::Device;
        using lfs::core::Tensor;

        lfs::core::Camera camera(
            Tensor::from_vector({1.0f, 0.0f, 0.0f,
                                 0.0f, 1.0f, 0.0f,
                                 0.0f, 0.0f, 1.0f},
                                {size_t{3}, size_t{3}}, Device::CPU),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{3}}, Device::CPU),
            // Off the pixel edges, where float noise would pick the pixel.
            500.0f, 600.0f, 320.5f, 240.5f,
            Tensor(), Tensor(), lfs::core::CameraModelType::PINHOLE,
            "test.png", {}, {}, 640, 480, 8);
        lfs::core::PointCloud points(
            Tensor::from_vector({0.0f, 0.0f, 2.0f,
                                 0.12f, -0.08f, 2.0f,
                                 -0.08f, 0.10f, 2.0f},
                                {size_t{3}, size_t{3}}, Device::CPU),
            Tensor::from_vector({1.0f, 0.0f, 0.0f,
                                 0.0f, 1.0f, 0.0f,
                                 0.0f, 0.0f, 1.0f},
                                {size_t{3}, size_t{3}}, Device::CPU));
        auto engine = lfs::rendering::RenderingEngine::create();
        ASSERT_TRUE(engine->initialize());

        const auto expect_pixels = [&](const std::optional<detail::GTComparisonPixelRegion> region,
                                       const std::array<glm::ivec2, 3>& centers,
                                       const int radius) {
            const auto render_camera = detail::buildGTRenderCamera(
                camera, {320, 240}, glm::mat4(1.0f), region);
            ASSERT_TRUE(render_camera);
            lfs::rendering::PointCloudRenderRequest request;
            request.frame_view.size = {320, 240};
            request.frame_view.rotation = render_camera->rotation;
            request.frame_view.translation = render_camera->translation;
            request.frame_view.intrinsics_override = render_camera->intrinsics;
            request.render.voxel_size = 0.02f;
            auto rendered = engine->renderPointCloudImage(points, request);
            ASSERT_TRUE(rendered) << rendered.error();
            ASSERT_TRUE(rendered->image);
            const auto image = rendered->image->cpu().contiguous();
            const float* pixels = image.ptr<float>();
            for (int channel = 0; channel < 3; ++channel) {
                SCOPED_TRACE(channel);
                glm::ivec2 minimum{320, 240};
                glm::ivec2 maximum{-1, -1};
                for (int y = 0; y < 240; ++y) {
                    for (int x = 0; x < 320; ++x) {
                        // Point-cloud images and GT pixel coordinates both use top-down rows.
                        if (pixels[channel * 320 * 240 + y * 320 + x] > 0.5f) {
                            minimum = glm::min(minimum, glm::ivec2(x, y));
                            maximum = glm::max(maximum, glm::ivec2(x, y));
                        }
                    }
                }
                EXPECT_EQ(minimum, centers[channel] - glm::ivec2(radius));
                EXPECT_EQ(maximum, centers[channel] + glm::ivec2(radius));
            }
        };

        // The same three projected points in a half-size Fit preview and native crops.
        expect_pixels(std::nullopt, {{{160, 120}, {175, 108}, {150, 135}}}, 3);
        expect_pixels(detail::GTComparisonPixelRegion{.origin = {100, 50}, .full_extent = {640, 480}},
                      {{{220, 190}, {250, 166}, {200, 220}}}, 6);
        expect_pixels(detail::GTComparisonPixelRegion{.origin = {117, 37}, .full_extent = {640, 480}},
                      {{{203, 203}, {233, 179}, {183, 233}}}, 6);
    }

    TEST(SplitViewServiceTest, ActualSizeCropScalesUndistortedIntrinsicsBeforeOffset) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        Camera camera(
            Tensor::from_vector(
                {1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f,
                 0.0f, 0.0f, 1.0f},
                {size_t{3}, size_t{3}},
                Device::CPU),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{3}}, Device::CPU),
            500.0f,
            600.0f,
            320.0f,
            240.0f,
            Tensor::from_vector({-0.08f, 0.01f}, {size_t{2}}, Device::CPU),
            Tensor(),
            CameraModelType::PINHOLE,
            "test.png",
            {},
            {},
            640,
            480,
            9);
        camera.precompute_undistortion();
        ASSERT_TRUE(camera.is_undistort_precomputed());
        const auto& undistort = camera.undistort_params();
        const auto scaled = lfs::core::scale_undistort_params(
            undistort, 1001, 751);
        const glm::ivec2 full_extent{
            scaled.dst_width,
            scaled.dst_height};
        const glm::ivec2 crop_origin{37, 29};

        const auto render_camera = detail::buildGTRenderCamera(
            camera,
            {320, 240},
            glm::mat4(1.0f),
            detail::GTComparisonPixelRegion{
                .origin = crop_origin,
                .full_extent = full_extent,
                .full_intrinsics = lfs::rendering::CameraIntrinsics{
                    .focal_x = scaled.dst_fx,
                    .focal_y = scaled.dst_fy,
                    .center_x = scaled.dst_cx,
                    .center_y = scaled.dst_cy}});
        ASSERT_TRUE(render_camera);
        ASSERT_TRUE(render_camera->intrinsics);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_x, scaled.dst_fx);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_y, scaled.dst_fy);
        EXPECT_FLOAT_EQ(
            render_camera->intrinsics->center_x,
            scaled.dst_cx - static_cast<float>(crop_origin.x));
        EXPECT_FLOAT_EQ(
            render_camera->intrinsics->center_y,
            scaled.dst_cy - static_cast<float>(crop_origin.y));
    }

    TEST(SplitViewServiceTest, RestoredUndistortionCalibrationSurvivesTransformCopies) {
        using lfs::core::Camera;
        using lfs::core::CameraCalibration;
        using lfs::core::CameraModelType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        const auto rotation = Tensor::from_vector(
            {1.0f, 0.0f, 0.0f,
             0.0f, 1.0f, 0.0f,
             0.0f, 0.0f, 1.0f},
            {size_t{3}, size_t{3}}, Device::CPU);
        const auto translation =
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{3}}, Device::CPU);
        const CameraCalibration source{
            .fx = 801.25f,
            .fy = 799.75f,
            .cx = 639.5f,
            .cy = 359.25f,
            .width = 1280,
            .height = 720};
        const CameraCalibration destination{
            .fx = 733.125f,
            .fy = 731.875f,
            .cx = 602.75f,
            .cy = 341.5f,
            .width = 1207,
            .height = 683};

        const std::array models{
            CameraModelType::PINHOLE,
            CameraModelType::FISHEYE,
            CameraModelType::THIN_PRISM_FISHEYE};
        for (const auto model : models) {
            const auto radial = model == CameraModelType::PINHOLE
                                    ? Tensor::from_vector({-0.08f, 0.01f}, {size_t{2}}, Device::CPU)
                                    : Tensor::from_vector(
                                          {0.04f, -0.005f, 0.001f, -0.0002f},
                                          {size_t{4}}, Device::CPU);
            const auto tangential = model == CameraModelType::THIN_PRISM_FISHEYE
                                        ? Tensor::from_vector(
                                              {0.001f, -0.0015f, 0.0005f, -0.0004f},
                                              {size_t{4}}, Device::CPU)
                                        : Tensor();
            for (const bool prepared : {false, true}) {
                SCOPED_TRACE(static_cast<int>(model));
                SCOPED_TRACE(prepared);
                Camera camera(
                    rotation, translation,
                    source.fx, source.fy, source.cx, source.cy,
                    radial, tangential, model,
                    "calibration.png", "calibration.png", {},
                    source.width, source.height, 101);
                camera.restore_undistortion_state(
                    source, destination, prepared, true);

                ASSERT_TRUE(camera.is_undistort_precomputed());
                EXPECT_EQ(camera.is_undistort_prepared(), prepared);
                const auto& params = camera.undistort_params();
                EXPECT_FLOAT_EQ(params.src_fx, source.fx);
                EXPECT_FLOAT_EQ(params.src_fy, source.fy);
                EXPECT_FLOAT_EQ(params.src_cx, source.cx);
                EXPECT_FLOAT_EQ(params.src_cy, source.cy);
                EXPECT_EQ(params.src_width, source.width);
                EXPECT_EQ(params.src_height, source.height);
                EXPECT_FLOAT_EQ(params.dst_fx, destination.fx);
                EXPECT_FLOAT_EQ(params.dst_fy, destination.fy);
                EXPECT_FLOAT_EQ(params.dst_cx, destination.cx);
                EXPECT_FLOAT_EQ(params.dst_cy, destination.cy);
                EXPECT_EQ(params.dst_width, destination.width);
                EXPECT_EQ(params.dst_height, destination.height);
                EXPECT_EQ(params.model_type, model);
                EXPECT_TRUE(params.crop_solve_failed);

                Camera transformed(camera, camera.world_view_transform());
                EXPECT_TRUE(transformed.is_undistort_precomputed());
                EXPECT_EQ(transformed.is_undistort_prepared(), prepared);
                EXPECT_EQ(transformed.undistort_params().src_width, source.width);
                EXPECT_EQ(transformed.undistort_params().dst_width, destination.width);
                EXPECT_FLOAT_EQ(transformed.undistort_params().dst_fx, destination.fx);
                EXPECT_EQ(transformed.undistort_params().model_type, model);
                EXPECT_EQ(
                    transformed.undistort_params().num_distortion,
                    params.num_distortion);
                EXPECT_TRUE(transformed.undistort_params().crop_solve_failed);
                for (int i = 0; i < 12; ++i) {
                    EXPECT_FLOAT_EQ(
                        transformed.undistort_params().distortion[i],
                        params.distortion[i]);
                }
                const auto& current = prepared ? destination : source;
                EXPECT_FLOAT_EQ(transformed.focal_x(), current.fx);
                EXPECT_FLOAT_EQ(transformed.focal_y(), current.fy);
                EXPECT_FLOAT_EQ(transformed.center_x(), current.cx);
                EXPECT_FLOAT_EQ(transformed.center_y(), current.cy);
                EXPECT_EQ(transformed.camera_width(), current.width);
                EXPECT_EQ(transformed.camera_height(), current.height);
            }
        }
    }

    TEST(RenderingManagerActualSizeStateTest,
         PublishesOnlyAtCommitAndRetainsAcrossResourceInvalidation) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        const detail::GTComparisonSourceKey source_key{
            .camera_uid = 17,
            .image_path = "frame.png"};
        const RenderingManager::GTComparisonActualFrame::Snapshot prepared{
            .source_key = source_key,
            .source_generation = 9,
            .full_extent = {400, 300},
            .framebuffer_extent = {200, 120},
            .crop = {
                .origin = {30, 15},
                .extent = {100, 80}}};

        manager.state().gt_comparison_actual_size_state_.source_key = source_key;
        manager.state().gt_comparison_actual_size_state_.source_generation = 9;
        manager.state().gt_comparison_actual_size_state_.full_extent = {400, 300};
        manager.state().gt_comparison_actual_size_state_.framebuffer_extent = {200, 120};
        manager.state().gt_comparison_actual_size_state_.crop = prepared.crop;
        manager.state().gt_comparison_actual_size_state_.fit_fallback =
            std::make_shared<lfs::core::Tensor>();
        manager.gt_comparison_image_cache_.emplace_back();

        RenderingManager::GTComparisonActualFrame candidate;
        candidate.snapshot = prepared;
        EXPECT_FALSE(manager.isGTComparisonActualSizeActive());
        EXPECT_EQ(manager.getGTComparisonCropOrigin(), glm::ivec2(0, 0));
        EXPECT_TRUE(manager.state().gt_comparison_actual_size_state_.fit_fallback);

        manager.state().gt_comparison_actual_size_state_.error = "previous native failure";
        EXPECT_FALSE(manager.getGTComparisonActualSizeError().empty());
        manager.publishGTComparisonActualFrame(manager.state(), *candidate.snapshot);
        EXPECT_TRUE(manager.getGTComparisonActualSizeError().empty());
        EXPECT_TRUE(manager.isGTComparisonActualSizeActive());
        EXPECT_EQ(manager.getGTComparisonCropOrigin(), prepared.crop.origin);
        EXPECT_FALSE(manager.state().gt_comparison_actual_size_state_.fit_fallback);
        EXPECT_TRUE(manager.gt_comparison_image_cache_.empty());

        const auto bounds = manager.getContentBounds(manager.activeViewId(), {100, 60});
        EXPECT_FLOAT_EQ(bounds.x, 25.0f);
        EXPECT_FLOAT_EQ(bounds.y, 10.0f);
        EXPECT_FLOAT_EQ(bounds.width, 50.0f);
        EXPECT_FLOAT_EQ(bounds.height, 40.0f);

        manager.invalidateGTComparisonActualSizeResources(manager.state());
        EXPECT_TRUE(manager.isGTComparisonActualSizeActive());
        EXPECT_EQ(manager.getGTComparisonCropOrigin(), prepared.crop.origin);

        manager.state().gt_comparison_actual_size_state_.source_key = source_key;
        manager.state().gt_comparison_actual_size_state_.source_generation = 9;
        manager.state().gt_comparison_actual_size_state_.full_extent = prepared.full_extent;
        manager.state().gt_comparison_actual_size_state_.framebuffer_extent =
            prepared.framebuffer_extent;
        manager.state().gt_comparison_actual_size_state_.crop = prepared.crop;
        manager.setGTComparisonCropOrigin({60, 30});
        EXPECT_EQ(
            manager.state().gt_comparison_actual_size_state_.crop.origin,
            glm::ivec2(60, 30));
        EXPECT_EQ(manager.getGTComparisonCropOrigin(), prepared.crop.origin);

        auto replacement = prepared;
        replacement.crop = manager.state().gt_comparison_actual_size_state_.crop;
        manager.publishGTComparisonActualFrame(manager.state(), replacement);
        EXPECT_EQ(manager.getGTComparisonCropOrigin(), glm::ivec2(60, 30));

        // The production presentation path clears the snapshot when a newly
        // assembled Fit fallback replaces the native frame.
        manager.clearPublishedGTComparisonActualFrame(manager.state());
        EXPECT_FALSE(manager.isGTComparisonActualSizeActive());
        EXPECT_EQ(manager.getGTComparisonCropOrigin(), glm::ivec2(0, 0));
    }

    // The worker is stopped at the queue/decode/publication boundary so these
    // tests control completion order without filesystem timing or sleeps.
    class RenderingManagerGTComparisonReviewTest : public ::testing::Test {
    protected:
        screen::ScreenService views;
        RenderingManager manager{views};
        ViewId owner = views.activeView();
        ViewId other = views.screen().split(screen::AreaId{owner}, screen::SplitAxis::Columns, 0.5f).value;
        using Request = RenderingManager::GTComparisonPreviewRequest;
        using Full = RenderingManager::GTComparisonFullSourceRequest;
        using Status = RenderingManager::GTComparisonImageStatus;

        void SetUp() override {
            manager.gt_comparison_image_worker_.request_stop();
            manager.gt_comparison_image_cv_.notify_all();
            manager.gt_comparison_image_worker_.join();
            manager.retainVisibleViews({owner, other});
            manager.editViewSettings(owner, [](auto& s) { s.split_view_mode = SplitViewMode::GTComparison; });
        }
        auto image(glm::ivec2 size = {32, 24}) {
            return std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::empty(
                {3, static_cast<std::size_t>(size.y), static_cast<std::size_t>(size.x)},
                lfs::core::Device::CPU, lfs::core::DataType::UInt8));
        }
        Request request(int uid, glm::ivec2 size = {32, 24}) {
            return {.owner = owner, .camera_uid = uid, .image_path = std::to_string(uid) + ".png", .image_size = size};
        }
        Request beginForeground(Request request) {
            (void)manager.getOrQueueGTComparisonImage(request);
            auto result = *manager.pending_gt_comparison_image_request_;
            manager.pending_gt_comparison_image_request_.reset();
            manager.active_gt_comparison_worker_request_ = result;
            manager.active_gt_comparison_image_is_prefetch_ = false;
            return result;
        }
        Request beginPrefetch(Request request) {
            manager.queueGTComparisonImagePrefetch(request);
            EXPECT_FALSE(manager.prefetch_gt_comparison_image_requests_.empty());
            if (manager.prefetch_gt_comparison_image_requests_.empty())
                return {};
            auto result = manager.prefetch_gt_comparison_image_requests_.back();
            manager.prefetch_gt_comparison_image_requests_.pop_back();
            manager.active_gt_comparison_worker_request_ = result;
            manager.active_gt_comparison_image_is_prefetch_ = true;
            return result;
        }
        void ownership() {
            auto& a = manager.viewState(owner);
            a.gt_comparison_actual_size_state_.crop = {{11, 7}, {32, 24}};
            const auto source = image();
            manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
                .owner = owner,
                .status = Status::Ready,
                .source_key = {.camera_uid = 0},
                .cpu_source = source};
            manager.gt_comparison_cuda_owner_ = owner;
            manager.gt_comparison_cuda_image_ = source;
            manager.invalidateGTComparisonActualSizeResources(manager.viewState(other));
            ASSERT_TRUE(manager.gt_comparison_full_source_slot_);
            EXPECT_EQ(manager.gt_comparison_full_source_slot_->cpu_source, source);
            EXPECT_EQ(manager.gt_comparison_cuda_image_, source);
            EXPECT_EQ(a.gt_comparison_actual_size_state_.crop.origin, glm::ivec2(11, 7));
            manager.invalidateGTComparisonActualSizeTile(manager.viewState(other));
            EXPECT_EQ(manager.gt_comparison_cuda_image_, source);
            manager.dropViewStates();
            EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
            EXPECT_FALSE(manager.gt_comparison_cuda_image_);
        }
        void cropResizeAndPendingPan() {
            using namespace lfs::core;
            if (!gpu_backend_available(GpuBackend::CUDA))
                GTEST_SKIP() << "CUDA device required for native display upload";
            const Camera camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                                70.0f, 72.0f, 50.5f, 40.5f, Tensor(), Tensor(), CameraModelType::PINHOLE,
                                "0.png", "0.png", {}, 101, 81, 0);
            manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
                .owner = owner,
                .status = Status::Ready,
                .source_key = {.camera_uid = 0, .image_path = "0.png"},
                .generation = 1,
                .cpu_source = image({101, 81})};
            auto& view = manager.viewState(owner);
            auto frame = manager.prepareGTActualFrame(view, camera, {20, 18});
            ASSERT_TRUE(frame.snapshot);
            manager.publishGTComparisonActualFrame(view, *frame.snapshot);
            manager.setGTComparisonCropOrigin({11, 17}, owner);
            const glm::dvec2 center{21, 26};
            for (int i = 0; i < 20; ++i) {
                const glm::ivec2 extent = i % 2 ? glm::ivec2{20, 18} : glm::ivec2{21, 19};
                frame = manager.prepareGTActualFrame(view, camera, extent);
                ASSERT_TRUE(frame.snapshot);
                manager.publishGTComparisonActualFrame(view, *frame.snapshot);
                EXPECT_EQ(view.gt_comparison_actual_size_state_.desired_crop_center, center);
            }
            EXPECT_EQ(frame.snapshot->crop.origin, glm::ivec2(11, 17));
            // A resize has prepared a new tile but the user still sees the old
            // committed crop. Panning must anchor to that displayed extent.
            frame = manager.prepareGTActualFrame(view, camera, {21, 19});
            ASSERT_TRUE(frame.snapshot);
            manager.setGTComparisonCropOrigin({9, 14}, owner);
            const glm::dvec2 panned_center{19, 23};
            EXPECT_EQ(view.gt_comparison_actual_size_state_.desired_crop_center, panned_center);
            frame = manager.prepareGTActualFrame(view, camera, {21, 19});
            ASSERT_TRUE(frame.snapshot);
            EXPECT_EQ(view.gt_comparison_actual_size_state_.desired_crop_center, panned_center);
            EXPECT_EQ(frame.snapshot->crop, detail::cropGTComparisonFromCenter({101, 81}, {21, 19}, panned_center));
        }
        void sameSourceRedecodeKeepsCrop() {
            using namespace lfs::core;
            if (!gpu_backend_available(GpuBackend::CUDA))
                GTEST_SKIP() << "CUDA device required for native display upload";
            const Camera camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                                70.0f, 72.0f, 50.5f, 40.5f, Tensor(), Tensor(), CameraModelType::PINHOLE,
                                "0.png", "0.png", {}, 101, 81, 0);
            const auto ready_slot = [&](const std::uint64_t generation) {
                manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
                    .owner = owner,
                    .status = Status::Ready,
                    .source_key = {.camera_uid = 0, .image_path = "0.png"},
                    .generation = generation,
                    .cpu_source = image({101, 81})};
            };
            ready_slot(1);
            auto& view = manager.viewState(owner);
            auto frame = manager.prepareGTActualFrame(view, camera, {20, 18});
            ASSERT_TRUE(frame.snapshot);
            manager.publishGTComparisonActualFrame(view, *frame.snapshot);
            manager.setGTComparisonCropOrigin({11, 17}, owner);
            const auto panned = view.gt_comparison_actual_size_state_.desired_crop_center;

            // A late decode of the same image must not recentre the user's crop.
            ready_slot(2);
            frame = manager.prepareGTActualFrame(view, camera, {20, 18});
            ASSERT_TRUE(frame.snapshot);
            EXPECT_EQ(view.gt_comparison_actual_size_state_.desired_crop_center, panned);
            EXPECT_EQ(frame.snapshot->crop.origin, glm::ivec2(11, 17));
        }
        void pendingPanWhileLoading() {
            using namespace lfs::core;
            if (!gpu_backend_available(GpuBackend::CUDA))
                GTEST_SKIP() << "CUDA device required for native display upload";
            auto settings = manager.settingsForView(owner);
            settings.gt_comparison_actual_size = true;
            ASSERT_TRUE(manager.updateSettingsForView(
                owner, settings, DirtyFlag::SPLIT_VIEW));
            manager.setCurrentCameraId(0);
            EXPECT_TRUE(manager.isGTComparisonActive());
            EXPECT_TRUE(manager.isGTComparisonActualSizeRequested(owner));
            EXPECT_FALSE(manager.isGTComparisonActualSizeActive(owner));

            manager.setGTComparisonCropOffsetFromCenter({-12, 7}, owner);
            EXPECT_TRUE(manager.isGTComparisonActive());
            EXPECT_TRUE(manager.isGTComparisonActualSizeRequested(owner));
            EXPECT_EQ(manager.getCurrentCameraId(), 0);
            auto& view = manager.viewState(owner);
            ASSERT_EQ(view.gt_comparison_actual_size_state_.pending_pan_camera_uid,
                      std::optional{0});
            EXPECT_EQ(view.gt_comparison_actual_size_state_.pending_pan_offset,
                      glm::ivec2(-12, 7));

            const Camera camera(Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                                70.0f, 72.0f, 50.5f, 40.5f, Tensor(), Tensor(), CameraModelType::PINHOLE,
                                "0.png", "0.png", {}, 101, 81, 0);
            manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
                .owner = owner,
                .status = Status::Ready,
                .source_key = {.camera_uid = 0, .image_path = "0.png"},
                .generation = 1,
                .cpu_source = image({101, 81})};
            const auto frame = manager.prepareGTActualFrame(view, camera, {20, 18});
            ASSERT_TRUE(frame.snapshot);
            EXPECT_FALSE(view.gt_comparison_actual_size_state_.pending_pan_camera_uid);
            const glm::dvec2 desired_center = glm::dvec2(101, 81) * 0.5 +
                                              glm::dvec2(-12, 7);
            EXPECT_EQ(view.gt_comparison_actual_size_state_.desired_crop_center,
                      desired_center);
            EXPECT_EQ(frame.snapshot->crop,
                      detail::cropGTComparisonFromCenter(
                          {101, 81}, {20, 18}, desired_center));
        }
        void globalInvalidation() {
            auto& a = manager.viewState(owner);
            const auto source = image();
            a.gt_comparison_actual_size_state_.cpu_source = source;
            a.gt_comparison_actual_size_state_.cuda_source = source;
            a.gt_comparison_actual_size_state_.crop = {{11, 7}, {32, 24}};
            manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
                .owner = owner,
                .status = Status::Ready,
                .cpu_source = source};
            manager.invalidateGTComparisonImageCache(manager.viewState(other));
            EXPECT_FALSE(a.gt_comparison_actual_size_state_.cpu_source);
            EXPECT_FALSE(a.gt_comparison_actual_size_state_.cuda_source);
            EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
            EXPECT_EQ(a.gt_comparison_actual_size_state_.crop.origin, glm::ivec2(0));
        }
        void cameraSwitch() {
            manager.setCurrentCameraId(0);
            (void)manager.getOrQueueGTComparisonFullSource({.owner = owner, .source_key = {.camera_uid = 0, .image_path = "0.png"}});
            const auto old = *manager.pending_gt_comparison_full_source_request_;
            manager.pending_gt_comparison_full_source_request_.reset();
            manager.active_gt_comparison_worker_request_ = old;
            manager.setCurrentCameraId(1);
            EXPECT_EQ(manager.viewState(owner).gt_comparison_camera_uid_, 1);
            EXPECT_EQ(manager.viewState(other).gt_comparison_camera_uid_, -1);
            (void)manager.getOrQueueGTComparisonFullSource({.owner = owner, .source_key = {.camera_uid = 1, .image_path = "1.png"}});
            EXPECT_EQ(manager.completeGTComparisonImage(old, image(), {}, false), kNoView);
            ASSERT_TRUE(manager.gt_comparison_full_source_slot_);
            EXPECT_EQ(manager.gt_comparison_full_source_slot_->status, Status::Loading);
            EXPECT_EQ(manager.gt_comparison_full_source_slot_->source_key.camera_uid, 1);
            const auto current = *manager.pending_gt_comparison_full_source_request_;
            manager.pending_gt_comparison_full_source_request_.reset();
            manager.active_gt_comparison_worker_request_ = current;
            const auto pixels = image();
            EXPECT_EQ(manager.completeGTComparisonImage(current, pixels, {}, false), owner);
            EXPECT_EQ(manager.gt_comparison_full_source_slot_->cpu_source, pixels);
            EXPECT_EQ(manager.gt_comparison_full_source_slot_->source_key.camera_uid, 1);
            auto first = beginForeground(request(0));
            auto second = request(1);
            (void)manager.getOrQueueGTComparisonImage(second);
            EXPECT_EQ(manager.completeGTComparisonImage(first, image(), {}, false), kNoView);
            EXPECT_TRUE(manager.gt_comparison_image_cache_.empty());
        }
        void budget() {
            auto foreground = beginForeground(request(0, {8193, 4321}));
            auto displayed = image(foreground.image_size);
            EXPECT_EQ(manager.completeGTComparisonImage(foreground, displayed, {}, false), owner);
            manager.queueGTComparisonImagePrefetch(request(1, {8193, 4321}));
            EXPECT_TRUE(manager.prefetch_gt_comparison_image_requests_.empty());
            auto speculative = beginPrefetch(request(1, {1024, 1024}));
            manager.queueGTComparisonImagePrefetch(request(2, {2048, 2048}));
            manager.queueGTComparisonImagePrefetch(request(3, {2048, 2048}));
            EXPECT_EQ(manager.prefetch_gt_comparison_image_requests_.size(), 1u);
            // Admission changes while decode is in flight: the newly displayed
            // image alone exceeds the budget. Completion must not evict it.
            auto replacement = request(4, {8193, 8193});
            (void)manager.getOrQueueGTComparisonImage(replacement);
            replacement = *manager.pending_gt_comparison_image_request_;
            auto replacement_image = image(replacement.image_size);
            manager.insertGTComparisonImageCacheEntry(replacement, replacement_image, {}, std::chrono::steady_clock::now());
            EXPECT_EQ(manager.completeGTComparisonImage(speculative, image(speculative.image_size), {}, false), kNoView);
            ASSERT_EQ(manager.gt_comparison_image_cache_.size(), 1u);
            EXPECT_EQ(manager.gt_comparison_image_cache_.front().image, replacement_image);
            EXPECT_FALSE(manager.active_gt_comparison_worker_request_);
        }
        void immutableEpoch(bool promote) {
            auto decoded = beginPrefetch(request(1));
            if (promote) {
                (void)manager.getOrQueueGTComparisonImage(request(1));
                EXPECT_FALSE(manager.active_gt_comparison_image_is_prefetch_);
            }
            manager.invalidateGTComparisonImageCache(manager.viewState(owner));
            (void)manager.getOrQueueGTComparisonImage(request(1));
            ASSERT_TRUE(manager.pending_gt_comparison_image_request_);
            EXPECT_NE(decoded.cache_epoch, manager.pending_gt_comparison_image_request_->cache_epoch);
            EXPECT_EQ(manager.completeGTComparisonImage(decoded, image(), {}, false), kNoView);
            EXPECT_TRUE(manager.gt_comparison_image_cache_.empty());
            EXPECT_TRUE(manager.pending_gt_comparison_image_request_);
        }
        void calibration(bool prefetch = false, bool promote = false) {
            manager.invalidateGTComparisonImageCache(manager.viewState(owner));
            using namespace lfs::core;
            auto camera = std::make_shared<Camera>(Tensor::eye(3, Device::CPU),
                                                   Tensor::zeros({3}, Device::CPU), 24.0f, 23.0f, 16.0f, 12.0f,
                                                   Tensor(), Tensor(), CameraModelType::PINHOLE, "0.png", "0.png", std::filesystem::path{}, 32, 24, 0);
            auto r = request(0);
            r.camera = camera;
            auto old = prefetch ? beginPrefetch(r) : beginForeground(r);
            if (promote)
                (void)manager.getOrQueueGTComparisonImage(r);
            camera->adopt_undistortion({});
            EXPECT_EQ(manager.completeGTComparisonImage(old, image(), {}, false), kNoView);
            EXPECT_TRUE(manager.gt_comparison_image_cache_.empty());
            auto next = beginForeground(r);
            EXPECT_NE(old.calibration_revision, next.calibration_revision);
            EXPECT_EQ(manager.completeGTComparisonImage(next, image(), {}, false), owner);
        }
        void prefetchOnlyAndPromotion() {
            auto speculative = beginPrefetch(request(1));
            EXPECT_EQ(manager.completeGTComparisonImage(speculative, image(), {}, false), kNoView);
            ASSERT_EQ(manager.gt_comparison_image_cache_.size(), 1u);
            auto promoted = beginPrefetch(request(2));
            (void)manager.getOrQueueGTComparisonImage(request(2));
            EXPECT_EQ(manager.completeGTComparisonImage(promoted, image(), {}, false), owner);
            ASSERT_EQ(manager.gt_comparison_image_cache_.size(), 2u);
            auto cancelled = beginPrefetch(request(3));
            EXPECT_EQ(manager.completeGTComparisonImage(cancelled, {}, "cancelled", true), kNoView);
            EXPECT_FALSE(manager.active_gt_comparison_worker_request_);
        }
    };

    TEST_F(RenderingManagerGTComparisonReviewTest, PreparedResizeAndPanPreserveDesiredCenter) { cropResizeAndPendingPan(); }
    TEST_F(RenderingManagerGTComparisonReviewTest, PanWhileNativeSourceLoadsKeepsRequestAndAppliesIntent) { pendingPanWhileLoading(); }
    TEST_F(RenderingManagerGTComparisonReviewTest, SameSourceRedecodeKeepsPannedCrop) { sameSourceRedecodeKeepsCrop(); }
    TEST_F(RenderingManagerGTComparisonReviewTest, UnrelatedViewResetPreservesOwnerAndTeardownReleases) { ownership(); }
    TEST_F(RenderingManagerGTComparisonReviewTest, SameSizedCameraSwitchRejectsPreviousFitAndNativeCompletion) { cameraSwitch(); }
    TEST_F(RenderingManagerGTComparisonReviewTest, EightKAdmissionReservationsAndCompletionProtectDisplayedImage) { budget(); }
    TEST_F(RenderingManagerGTComparisonReviewTest, ObsoletePrefetchCannotBePromotedAcrossInvalidation) { immutableEpoch(false); }
    TEST_F(RenderingManagerGTComparisonReviewTest, PromotedPrefetchRetainsItsDecodeEpoch) { immutableEpoch(true); }
    TEST_F(RenderingManagerGTComparisonReviewTest, CalibrationRevisionRejectsDecodedOldPixels) { calibration(); }
    TEST_F(RenderingManagerGTComparisonReviewTest, CalibrationRevisionRejectsPrefetchIncludingPromotion) {
        calibration(true, false);
        calibration(true, true);
    }
    TEST_F(RenderingManagerGTComparisonReviewTest, GlobalInvalidationFromOtherViewReleasesOwner) { globalInvalidation(); }

    TEST_F(RenderingManagerGTComparisonReviewTest, CacheOnlyCompletionHasNoRedrawConsumer) { prefetchOnlyAndPromotion(); }

    TEST(RenderingManagerActualSizeCacheTest,
         RetainsReadySourceAcrossTogglesAndClearsOnContextChanges) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        manager.gt_comparison_image_worker_.request_stop();
        manager.gt_comparison_image_cv_.notify_all();
        manager.gt_comparison_image_worker_.join();
        auto settings = manager.getSettings();
        settings.split_view_mode = SplitViewMode::GTComparison;
        settings.gt_comparison_actual_size = true;
        manager.updateSettings(settings);
        const detail::GTComparisonSourceKey key{.camera_uid = 17, .image_path = "frame.png"};
        const auto source = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::empty(
            {3, 8, 12}, lfs::core::Device::CPU, lfs::core::DataType::UInt8));
        const auto seed_source = [&] {
            manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
                .owner = manager.activeViewId(),
                .status = RenderingManager::GTComparisonImageStatus::Ready,
                .source_key = key,
                .generation = manager.gt_comparison_full_source_generation_,
                .cpu_source = source};
        };
        seed_source();
        const auto generation = manager.gt_comparison_full_source_generation_;
        manager.state().gt_comparison_actual_size_state_.cpu_source = source;
        manager.state().gt_comparison_actual_size_state_.visible_tile = source;
        manager.state().gt_comparison_actual_size_state_.error = "old error";
        settings.gt_comparison_actual_size = false;
        manager.updateSettings(settings);
        ASSERT_TRUE(manager.gt_comparison_full_source_slot_);
        EXPECT_EQ(manager.gt_comparison_full_source_slot_->cpu_source, source);
        EXPECT_EQ(manager.gt_comparison_full_source_generation_, generation);
        EXPECT_FALSE(manager.state().gt_comparison_actual_size_state_.cpu_source);
        EXPECT_FALSE(manager.state().gt_comparison_actual_size_state_.visible_tile);
        EXPECT_TRUE(manager.getGTComparisonActualSizeError().empty());
        settings.gt_comparison_actual_size = true;
        manager.updateSettings(settings);
        const auto hit = manager.getOrQueueGTComparisonFullSource({.source_key = key});
        EXPECT_EQ(hit.source, source);
        EXPECT_EQ(hit.generation, generation);
        EXPECT_FALSE(manager.pending_gt_comparison_full_source_request_);

        settings.gt_comparison_actual_size = false;
        manager.updateSettings(settings);
        settings.gt_comparison_mode = GTComparisonMode::Depth;
        manager.updateSettings(settings);
        EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
        settings.gt_comparison_mode = GTComparisonMode::RGB;
        manager.updateSettings(settings);
        seed_source();
        manager.setCurrentCameraId(18);
        EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
        seed_source();
        settings.split_view_mode = SplitViewMode::Disabled;
        manager.updateSettings(settings);
        EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
        seed_source();
        manager.invalidateGTComparisonImageCache(manager.state());
        EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
        seed_source();
        const auto miss = manager.getOrQueueGTComparisonFullSource(
            {.source_key = {.camera_uid = 17, .image_path = "replacement.png"}});
        EXPECT_EQ(miss.status, RenderingManager::GTComparisonImageStatus::Loading);
        EXPECT_FALSE(miss.source);
    }

    TEST(RenderingManagerActualSizeCacheTest,
         RetryAndCancellationPreserveOnlyCurrentWork) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        manager.retainVisibleViews({manager.activeViewId()});
        manager.gt_comparison_image_worker_.request_stop();
        manager.gt_comparison_image_cv_.notify_all();
        manager.gt_comparison_image_worker_.join();
        auto settings = manager.getSettings();
        settings.split_view_mode = SplitViewMode::GTComparison;
        settings.gt_comparison_actual_size = true;
        manager.updateSettings(settings);
        const detail::GTComparisonSourceKey key{.camera_uid = 17, .image_path = "frame.png"};
        manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
            .owner = manager.activeViewId(),
            .status = RenderingManager::GTComparisonImageStatus::Failed,
            .source_key = key,
            .generation = manager.gt_comparison_full_source_generation_,
            .error = "decode failed",
            .failure_time = std::chrono::steady_clock::now()};
        manager.state().gt_comparison_actual_size_state_.error = "decode failed";
        manager.state().dirty_mask_.store(0);
        EXPECT_FALSE(manager.pollDirtyState());
        manager.gt_comparison_full_source_slot_->failure_time -= std::chrono::seconds(3);
        EXPECT_TRUE(manager.pollDirtyState());
        EXPECT_NE(manager.state().dirty_mask_.load() & DirtyFlag::SPLIT_VIEW, 0u);
        manager.gt_comparison_full_source_slot_->failure_time = std::chrono::steady_clock::now();
        EXPECT_EQ(manager.getOrQueueGTComparisonFullSource({.source_key = key}).status,
                  RenderingManager::GTComparisonImageStatus::Failed);
        EXPECT_FALSE(manager.pending_gt_comparison_full_source_request_);
        manager.retryGTComparisonActualSize();
        EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
        EXPECT_TRUE(manager.getGTComparisonActualSizeError().empty());
        const auto pending = manager.getOrQueueGTComparisonFullSource({.source_key = key});
        manager.active_gt_comparison_worker_request_ = *manager.pending_gt_comparison_full_source_request_;
        manager.pending_gt_comparison_full_source_request_.reset();
        manager.retryGTComparisonActualSize();
        const auto same = manager.getOrQueueGTComparisonFullSource({.source_key = key});
        EXPECT_EQ(same.generation, pending.generation);
        EXPECT_TRUE(manager.active_gt_comparison_worker_request_);
        EXPECT_FALSE(manager.pending_gt_comparison_full_source_request_);

        settings.gt_comparison_actual_size = false;
        manager.updateSettings(settings);
        EXPECT_FALSE(manager.gt_comparison_full_source_slot_);
        EXPECT_FALSE(manager.pending_gt_comparison_full_source_request_);
        EXPECT_GT(manager.gt_comparison_full_source_generation_, pending.generation);
        const auto& stale = std::get<RenderingManager::GTComparisonFullSourceRequest>(
            *manager.active_gt_comparison_worker_request_);
        EXPECT_NE(stale.generation, manager.gt_comparison_full_source_generation_);

        settings.gt_comparison_actual_size = true;
        manager.updateSettings(settings);
        const auto source = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::empty(
            {3, 8, 12}, lfs::core::Device::CPU, lfs::core::DataType::UInt8));
        manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
            .owner = manager.activeViewId(),
            .status = RenderingManager::GTComparisonImageStatus::Ready,
            .source_key = key,
            .generation = manager.gt_comparison_full_source_generation_,
            .cpu_source = source};
        manager.state().gt_comparison_actual_size_state_.tile_failure =
            RenderingManager::GTComparisonActualSizeState::TileFailure{.error = "tile failed"};
        manager.state().gt_comparison_actual_size_state_.error = "tile failed";
        manager.state().dirty_mask_.store(0);
        EXPECT_TRUE(manager.pollDirtyState());
        manager.retryGTComparisonActualSize();
        EXPECT_FALSE(manager.state().gt_comparison_actual_size_state_.tile_failure);
        EXPECT_TRUE(manager.getGTComparisonActualSizeError().empty());
        EXPECT_EQ(manager.getOrQueueGTComparisonFullSource({.source_key = key}).source, source);
        EXPECT_FALSE(manager.pending_gt_comparison_full_source_request_);
    }

    TEST(RenderingManagerGTComparisonGenerationTest,
         SplitLeftGenerationRemainsMonotonicAcrossInvalidations) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto source_a = lfs::core::Tensor::empty(
            {3, 4, 6}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto source_b = lfs::core::Tensor::empty(
            {3, 4, 6}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        auto source_c = lfs::core::Tensor::empty(
            {3, 4, 6}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        constexpr glm::ivec2 source_size{6, 4};

        manager.updateSplitLeftCpuSourceIdentity(manager.state(),
                                                 &source_a, source_size, 11, false);
        const auto generation_a = manager.state().split_left_image_generation_;
        EXPECT_NE(generation_a, 0u);
        EXPECT_NE(generation_a & RenderingManager::SPLIT_LEFT_GENERATION_BIT, 0u);

        manager.invalidateGTComparisonImageCache(manager.state());
        EXPECT_EQ(manager.state().split_left_image_generation_, generation_a);
        EXPECT_EQ(manager.state().split_left_source_, nullptr);

        manager.updateSplitLeftCpuSourceIdentity(manager.state(),
                                                 &source_b, source_size, 12, false);
        const auto generation_b = manager.state().split_left_image_generation_;
        EXPECT_GT(generation_b, generation_a);

        lfs::vis::ViewportInteropSlotInputs interop{
            .source_ok = true,
            .frame_slot_in_range = true,
            .target_present = true,
            .target_size_matches = true,
            .target_valid_size_matches = true,
            .target_interop_valid = true,
            .target_layout_read_only = true,
            .source_generation = generation_b,
            .uploaded_source_generation = generation_a};
        EXPECT_NE(
            lfs::vis::decideViewportInteropEarly(interop).action,
            lfs::vis::ViewportInteropAction::CacheHit);

        interop.uploaded_source_generation = generation_b;
        EXPECT_EQ(
            lfs::vis::decideViewportInteropEarly(interop).action,
            lfs::vis::ViewportInteropAction::CacheHit);
        manager.updateSplitLeftCpuSourceIdentity(manager.state(),
                                                 &source_b, source_size, 12, false);
        EXPECT_EQ(manager.state().split_left_image_generation_, generation_b);

        manager.invalidateGTComparisonActualSizeResources(manager.state());
        EXPECT_EQ(manager.state().split_left_image_generation_, generation_b);
        EXPECT_EQ(manager.state().split_left_source_, nullptr);

        manager.updateSplitLeftCpuSourceIdentity(manager.state(),
                                                 &source_c, source_size, 13, true);
        EXPECT_GT(manager.state().split_left_image_generation_, generation_b);
    }

    TEST(RenderingManagerActualSizeFailureTest,
         KeyedCooldownRetainsFallbackAndAllowsRelevantChanges) {
        using State = RenderingManager::GTComparisonActualSizeState;
        State state;
        state.fit_fallback = std::make_shared<lfs::core::Tensor>();
        state.visible_tile = std::make_shared<lfs::core::Tensor>();
        state.tile_key = detail::GTComparisonTileKey{};

        const detail::GTComparisonTileKey failed_key{
            .source_generation = 4,
            .full_extent = {8192, 6144},
            .framebuffer_extent = {1920, 1080},
            .crop = {
                .origin = {3136, 2532},
                .extent = {1920, 1080}},
            .distorted = true};
        const auto failed_at =
            std::chrono::steady_clock::time_point(std::chrono::seconds(10));
        state.tile_failure = State::TileFailure{
            .key = failed_key,
            .time = failed_at,
            .error = "tile allocation failed"};

        EXPECT_TRUE(state.tile_failure->suppresses(
            failed_key,
            failed_at + std::chrono::seconds(1),
            RenderingManager::GT_COMPARISON_IMAGE_RETRY_COOLDOWN));
        EXPECT_FALSE(state.tile_failure->suppresses(
            failed_key,
            failed_at + RenderingManager::GT_COMPARISON_IMAGE_RETRY_COOLDOWN,
            RenderingManager::GT_COMPARISON_IMAGE_RETRY_COOLDOWN));

        for (int changed_field = 0; changed_field < 5; ++changed_field) {
            auto changed = failed_key;
            switch (changed_field) {
            case 0:
                ++changed.source_generation;
                break;
            case 1:
                ++changed.full_extent.x;
                break;
            case 2:
                ++changed.framebuffer_extent.y;
                break;
            case 3:
                ++changed.crop.origin.x;
                break;
            case 4:
                changed.distorted = false;
                break;
            }
            EXPECT_FALSE(state.tile_failure->suppresses(
                changed,
                failed_at + std::chrono::milliseconds(1),
                RenderingManager::GT_COMPARISON_IMAGE_RETRY_COOLDOWN));
        }

        state.invalidateTile();
        EXPECT_TRUE(state.fit_fallback);
        EXPECT_TRUE(state.tile_failure);
        EXPECT_FALSE(state.visible_tile);
        EXPECT_FALSE(state.tile_key);

        state.tile_failure.reset();
        EXPECT_FALSE(state.tile_failure);
        EXPECT_TRUE(state.fit_fallback);
    }

    TEST(RenderingManagerActualSizeFailureTest,
         PinholeUploadFailureRetriesAndReusesCache) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::MemoryDomain;
        using lfs::core::MemoryPressureCoordinator;
        using lfs::core::Tensor;

        // The allocator fault-injection hook is specific to CUDA device memory.
        if (!has_cuda_device())
            GTEST_SKIP() << "CUDA device required";
        const lfs::test::DefaultGpuBackendForTesting cuda_backend(lfs::core::GpuBackend::CUDA);
        ASSERT_TRUE(cuda_backend.switched());

        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        manager.gt_comparison_image_worker_.request_stop();
        manager.gt_comparison_image_cv_.notify_all();
        manager.gt_comparison_image_worker_.join();
        auto settings = manager.getSettings();
        settings.split_view_mode = SplitViewMode::GTComparison;
        settings.gt_comparison_mode = GTComparisonMode::RGB;
        settings.gt_comparison_actual_size = true;
        manager.updateSettings(settings);

        Camera camera(
            Tensor::from_vector(
                {1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f,
                 0.0f, 0.0f, 1.0f},
                {3, 3}, Device::CPU),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {3}, Device::CPU),
            24.0f, 23.0f, 16.0f, 12.0f,
            Tensor(), Tensor(), CameraModelType::PINHOLE,
            "frame.png", "frame.png", {}, 32, 24, 17);
        const detail::GTComparisonSourceKey source_key{
            .camera_uid = camera.uid(),
            .image_path = camera.image_path()};
        const auto source = std::make_shared<Tensor>(
            Tensor::zeros({3, 24, 32}, Device::CPU, DataType::UInt8));
        const auto fallback = std::make_shared<Tensor>(
            Tensor::zeros({3, 6, 8}, Device::CPU, DataType::UInt8));
        manager.gt_comparison_full_source_slot_ = RenderingManager::GTComparisonFullSourceSlot{
            .owner = manager.activeViewId(),
            .status = RenderingManager::GTComparisonImageStatus::Ready,
            .source_key = source_key,
            .generation = manager.gt_comparison_full_source_generation_,
            .cpu_source = source};
        auto& state = manager.state().gt_comparison_actual_size_state_;
        state.source_key = source_key;
        state.fit_fallback = fallback;

        std::atomic<bool> fail_upload{true};
        std::atomic<std::size_t> allocation_attempts{0};
        struct AllocationProbeReset {
            ~AllocationProbeReset() {
                MemoryPressureCoordinator::instance().set_allocation_probe(nullptr);
            }
        } reset_probe;
        MemoryPressureCoordinator::instance().set_allocation_probe(
            [&](const MemoryDomain domain, std::size_t) {
                if (domain != MemoryDomain::CudaDevice) {
                    return false;
                }
                ++allocation_attempts;
                return fail_upload.load();
            });

        constexpr glm::ivec2 viewport{16, 12};
        const auto failed = manager.prepareGTActualFrame(manager.state(), camera, viewport);
        ASSERT_EQ(failed.status, RenderingManager::GTComparisonImageStatus::Failed);
        EXPECT_GT(allocation_attempts.load(), 0u);
        EXPECT_FALSE(failed.tile);
        EXPECT_FALSE(failed.error.empty());
        EXPECT_EQ(manager.getGTComparisonActualSizeError(), failed.error);
        EXPECT_EQ(failed.fallback, fallback);
        EXPECT_EQ(state.fit_fallback, fallback);
        EXPECT_EQ(state.cpu_source, source);
        EXPECT_FALSE(state.visible_tile);
        EXPECT_FALSE(state.tile_key);
        ASSERT_TRUE(state.tile_failure);
        EXPECT_FALSE(state.tile_failure->key.distorted);

        const auto failed_attempts = allocation_attempts.load();
        const auto suppressed = manager.prepareGTActualFrame(manager.state(), camera, viewport);
        EXPECT_EQ(suppressed.status, RenderingManager::GTComparisonImageStatus::Failed);
        EXPECT_EQ(suppressed.error, failed.error);
        EXPECT_EQ(suppressed.fallback, fallback);
        EXPECT_EQ(allocation_attempts.load(), failed_attempts);

        fail_upload = false;
        manager.retryGTComparisonActualSize();
        EXPECT_FALSE(state.tile_failure);
        EXPECT_TRUE(manager.getGTComparisonActualSizeError().empty());
        ASSERT_TRUE(manager.gt_comparison_full_source_slot_);
        EXPECT_EQ(manager.gt_comparison_full_source_slot_->cpu_source, source);
        const auto ready = manager.prepareGTActualFrame(manager.state(), camera, viewport);
        ASSERT_EQ(ready.status, RenderingManager::GTComparisonImageStatus::Ready);
        ASSERT_TRUE(ready.tile && ready.tile->is_valid());
        EXPECT_EQ(ready.tile->device(), Device::GPU);
        EXPECT_EQ(ready.tile, manager.gt_comparison_cuda_image_);
        ASSERT_TRUE(state.visible_tile);
        EXPECT_EQ(state.visible_tile->device(), Device::CPU);
        EXPECT_EQ(manager.gt_comparison_cuda_source_, state.visible_tile.get());
        EXPECT_EQ(state.fit_fallback, fallback);
        EXPECT_FALSE(manager.isGTComparisonActualSizeActive());

        const auto cpu_tile = state.visible_tile;
        const auto generation = manager.state().split_left_image_generation_;
        EXPECT_NE(generation & RenderingManager::SPLIT_LEFT_GENERATION_BIT, 0u);
        const auto ready_attempts = allocation_attempts.load();
        fail_upload = true;
        const auto cached = manager.prepareGTActualFrame(manager.state(), camera, viewport);
        EXPECT_EQ(cached.status, RenderingManager::GTComparisonImageStatus::Ready);
        EXPECT_EQ(cached.tile, ready.tile);
        EXPECT_EQ(state.visible_tile, cpu_tile);
        EXPECT_EQ(manager.state().split_left_image_generation_, generation);
        EXPECT_EQ(allocation_attempts.load(), ready_attempts);

        ASSERT_TRUE(ready.snapshot);
        manager.publishGTComparisonActualFrame(manager.state(), *ready.snapshot);
        EXPECT_TRUE(manager.isGTComparisonActualSizeActive());
        EXPECT_FALSE(state.fit_fallback);
        EXPECT_TRUE(manager.getGTComparisonActualSizeError().empty());
    }

    TEST(SplitViewServiceTest, ActualSizeCaptureUsesExactTexelsFlipAndLetterbox) {
        constexpr int panel_width = 8;
        constexpr int panel_height = 6;
        constexpr std::size_t panel_pixels = panel_width * panel_height;
        std::vector<float> left_values(3 * panel_pixels);
        std::vector<float> right_values(3 * panel_pixels);
        for (int channel = 0; channel < 3; ++channel) {
            for (int y = 0; y < panel_height; ++y) {
                for (int x = 0; x < panel_width; ++x) {
                    const auto index = static_cast<std::size_t>(channel) * panel_pixels +
                                       static_cast<std::size_t>(y) * panel_width + x;
                    left_values[index] = 0.1f + channel * 0.2f + y * 0.01f + x * 0.001f;
                    right_values[index] = 0.5f + channel * 0.1f + y * 0.01f + x * 0.001f;
                }
            }
        }
        auto left = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::from_vector(
            left_values, {3, panel_height, panel_width}, lfs::core::Device::CPU));
        auto right = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::from_vector(
            right_values, {3, panel_height, panel_width}, lfs::core::Device::CPU));

        VulkanSplitViewParams params{
            .enabled = true,
            .left = {.image = left},
            .right = {.image = right, .flip_y = true},
            .split_position = 0.5f,
            .content_rect = {2, 1, panel_width, panel_height},
            .coordinate_extent = {12, 8},
            .background = {0.01f, 0.02f, 0.03f},
            .exact_texel_sampling = true};
        const auto output = composeSplitCaptureCpu(params, {12, 8});
        ASSERT_TRUE(output && output->is_valid());
        const SplitViewCpuDesc shared_params{
            .exact_texel_sampling = true,
            .left = {.image = left},
            .right = {.image = right, .flip_y = true},
            .split_position = params.split_position,
            .content_rect = params.content_rect,
            .coordinate_extent = params.coordinate_extent,
            .background = params.background};
        const auto shared_output = composeSplitViewCpuImage(shared_params, {12, 8});
        ASSERT_TRUE(shared_output && shared_output->is_valid());
        ASSERT_EQ(shared_output->numel(), output->numel());
        // Upstream captures publish upright HWC; the legacy test compositor is CHW.
        const auto shared_chw = shared_output->permute({2, 0, 1}).contiguous();
        for (std::size_t i = 0; i < output->numel(); ++i)
            EXPECT_FLOAT_EQ(shared_chw.ptr<float>()[i], output->ptr<float>()[i]) << i;
        const float* data = output->ptr<float>();
        constexpr std::size_t output_pixels = 12 * 8;
        const auto at = [&](const int channel, const int x, const int y) {
            return data[static_cast<std::size_t>(channel) * output_pixels +
                        static_cast<std::size_t>(y) * 12 + x];
        };

        EXPECT_FLOAT_EQ(at(0, 0, 0), 0.01f);
        EXPECT_FLOAT_EQ(at(1, 0, 0), 0.02f);
        EXPECT_FLOAT_EQ(at(0, 2, 1), left_values[0]);
        EXPECT_FLOAT_EQ(at(0, 3, 6), left_values[5 * panel_width + 1]);
        EXPECT_FLOAT_EQ(at(0, 8, 1), right_values[5 * panel_width + 6]);
        EXPECT_FLOAT_EQ(at(2, 9, 6), right_values[2 * panel_pixels + 7]);
        EXPECT_NEAR(at(0, 5, 1), 0.29f * 0.8f, 1.0e-6f);
    }

    TEST(SplitViewServiceTest, FitCaptureRetainsLinearSampling) {
        const std::vector<float> values{
            0.0f, 1.0f, 2.0f, 3.0f,
            0.0f, 1.0f, 2.0f, 3.0f,
            0.0f, 1.0f, 2.0f, 3.0f};
        auto image = std::make_shared<lfs::core::Tensor>(lfs::core::Tensor::from_vector(
            values, {3, 2, 2}, lfs::core::Device::CPU));
        VulkanSplitViewParams params{
            .enabled = true,
            .left = {.image = image},
            .right = {.image = image},
            .split_position = 0.75f,
            .content_rect = {0, 0, 10, 6},
            .coordinate_extent = {10, 6},
            .exact_texel_sampling = false};
        const auto output = composeSplitCaptureCpu(params, {10, 6});
        ASSERT_TRUE(output && output->is_valid());
        const float* data = output->ptr<float>();
        // Pixel-center UVs map (1, 1) to source coordinates (-0.2, 0),
        // where linear filtering clamps to the first texel.
        EXPECT_FLOAT_EQ(data[1 * 10 + 1], 0.0f);

        // Away from the edge and divider, (3, 2) maps to (0.2, 1/3).
        // Bilinear interpolation of {0, 1; 2, 3} gives 0.2 + 2/3 = 13/15,
        // rather than the first texel that nearest sampling would select.
        EXPECT_NEAR(data[2 * 10 + 3], 13.0f / 15.0f, 1.0e-6f);
    }

    namespace {
        std::shared_ptr<lfs::core::Camera> makeDistortedCamera(const int uid) {
            using lfs::core::Device;
            using lfs::core::Tensor;
            return std::make_shared<lfs::core::Camera>(
                Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
                500.0f, 510.0f, 320.0f, 240.0f,
                Tensor::from_vector({0.1f, 0.02f}, {2}, Device::CPU),
                Tensor::from_vector({0.003f, 0.004f}, {2}, Device::CPU),
                lfs::core::CameraModelType::PINHOLE,
                "distorted_" + std::to_string(uid) + ".png",
                std::filesystem::path{}, std::filesystem::path{}, 640, 480, uid);
        }
    } // namespace

    TEST(SplitViewServiceTest, GtComparisonUsesPrecomputedUndistortedPinhole) {
        const auto camera = makeDistortedCamera(7);
        lfs::core::UndistortParams params{};
        params.src_fx = 500.0f;
        params.src_fy = 510.0f;
        params.src_cx = 320.0f;
        params.src_cy = 240.0f;
        params.src_width = 640;
        params.src_height = 480;
        params.dst_fx = 450.0f;
        params.dst_fy = 460.0f;
        params.dst_cx = 300.0f;
        params.dst_cy = 200.0f;
        params.dst_width = 600;
        params.dst_height = 400;
        params.model_type = lfs::core::CameraModelType::PINHOLE;
        camera->adopt_undistortion(params);
        ASSERT_TRUE(camera->is_undistort_precomputed());
        ASSERT_FALSE(camera->is_undistort_prepared());

        EXPECT_EQ(detail::gtComparisonPreviewSize(*camera, {1200, 1200}), glm::ivec2(600, 400));
        EXPECT_EQ(detail::gtComparisonPreviewSize(*camera, {300, 300}), glm::ivec2(300, 200));

        const auto render_camera = detail::buildGTRenderCamera(*camera, {300, 200}, glm::mat4(1.0f));
        ASSERT_TRUE(render_camera.has_value());
        ASSERT_TRUE(render_camera->intrinsics.has_value());
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_x, 225.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->focal_y, 230.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->center_x, 150.0f);
        EXPECT_FLOAT_EQ(render_camera->intrinsics->center_y, 100.0f);
    }

    TEST_F(SceneManagerRenderStateTest, CameraUndistortionSurvivesUndoAndRedo) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::Dataset);
        auto& scene = manager.getScene();
        const auto group = scene.addCameraGroup("Cameras", lfs::core::NULL_NODE, 3);

        const auto precomputed = makeDistortedCamera(0);
        precomputed->precompute_undistortion();
        const auto prepared = makeDistortedCamera(1);
        prepared->prepare_undistortion();
        ASSERT_TRUE(prepared->is_undistort_prepared());
        const auto untouched = makeDistortedCamera(2);
        ASSERT_FALSE(untouched->is_undistort_precomputed());

        // Also verify undo restore on a radial-only camera with no tangential distortion tensor.
        const auto radial_only = std::make_shared<lfs::core::Camera>(
            lfs::core::Tensor::eye(3, lfs::core::Device::CPU),
            lfs::core::Tensor::zeros({3}, lfs::core::Device::CPU),
            500.0f, 510.0f, 320.0f, 240.0f,
            lfs::core::Tensor::from_vector({0.1f, 0.02f}, {2}, lfs::core::Device::CPU),
            lfs::core::Tensor{},
            lfs::core::CameraModelType::PINHOLE,
            "radial_only.png",
            std::filesystem::path{}, std::filesystem::path{}, 640, 480, 3);
        ASSERT_FALSE(radial_only->is_undistort_precomputed());
        {
            const auto id = scene.addCamera(radial_only->image_name(), group, radial_only);
            ASSERT_NE(id, lfs::core::NULL_NODE);
            const auto uuid = scene.getNodeById(id)->uuid;
            ASSERT_TRUE(manager.removeNodeWithResult(id));
            ASSERT_TRUE(op::undoHistory().undo().success);
            const auto* node = scene.getNodeByUuid(uuid);
            ASSERT_NE(node, nullptr);
            ASSERT_NE(node->camera, nullptr);
            EXPECT_TRUE(node->camera->is_undistort_precomputed());
            EXPECT_FALSE(node->camera->is_undistort_prepared());
            ASSERT_TRUE(op::undoHistory().redo().success);
        }

        const auto& solved = precomputed->undistort_params();
        for (const auto& original : {precomputed, prepared, untouched}) {
            SCOPED_TRACE(original->uid());
            const auto id = scene.addCamera(original->image_name(), group, original);
            ASSERT_NE(id, lfs::core::NULL_NODE);
            const auto uuid = scene.getNodeById(id)->uuid;
            const auto removed = manager.removeNodeWithResult(id);
            ASSERT_TRUE(removed) << removed.error();

            for (int pass = 0; pass < 2; ++pass) {
                ASSERT_EQ(scene.getNodeByUuid(uuid), nullptr);
                ASSERT_TRUE(op::undoHistory().undo().success);
                const auto* node = scene.getNodeByUuid(uuid);
                ASSERT_NE(node, nullptr);
                ASSERT_NE(node->camera, nullptr);
                const auto& restored = *node->camera;
                EXPECT_NE(node->camera, original);
                EXPECT_TRUE(restored.is_undistort_precomputed());
                EXPECT_EQ(restored.is_undistort_prepared(), original->is_undistort_prepared());
                EXPECT_EQ(restored.camera_width(), original->camera_width());
                EXPECT_EQ(restored.camera_height(), original->camera_height());
                EXPECT_EQ(restored.image_width(), original->image_width());
                EXPECT_EQ(restored.image_height(), original->image_height());
                EXPECT_FLOAT_EQ(restored.focal_x(), original->focal_x());
                EXPECT_FLOAT_EQ(restored.focal_y(), original->focal_y());
                EXPECT_FLOAT_EQ(restored.center_x(), original->center_x());
                EXPECT_FLOAT_EQ(restored.center_y(), original->center_y());
                EXPECT_FLOAT_EQ(restored.FoVx(), original->FoVx());
                EXPECT_FLOAT_EQ(restored.FoVy(), original->FoVy());

                const auto& params = restored.undistort_params();
                EXPECT_EQ(params.src_width, solved.src_width);
                EXPECT_EQ(params.src_height, solved.src_height);
                EXPECT_FLOAT_EQ(params.src_fx, solved.src_fx);
                EXPECT_FLOAT_EQ(params.src_fy, solved.src_fy);
                EXPECT_EQ(params.dst_width, solved.dst_width);
                EXPECT_EQ(params.dst_height, solved.dst_height);
                EXPECT_FLOAT_EQ(params.dst_fx, solved.dst_fx);
                EXPECT_FLOAT_EQ(params.dst_fy, solved.dst_fy);
                EXPECT_FLOAT_EQ(params.dst_cx, solved.dst_cx);
                EXPECT_FLOAT_EQ(params.dst_cy, solved.dst_cy);
                ASSERT_TRUE(op::undoHistory().redo().success);
            }
        }
    }

    TEST(CameraImageLoadTest, PreviewLoadsCanAvoidMutatingCameraImageDimensions) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        ensureCameraImageLoader();

        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        const auto image_path = std::filesystem::temp_directory_path() /
                                ("lfs_camera_preview_" + std::to_string(now) + ".png");
        auto image = Tensor::zeros({size_t{6}, size_t{8}, size_t{3}}, Device::CPU, DataType::UInt8);
        ASSERT_NO_THROW(lfs::core::save_image(image_path, image));

        Camera camera(
            Tensor::from_vector(
                {1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f,
                 0.0f, 0.0f, 1.0f},
                {size_t{3}, size_t{3}},
                Device::CPU),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{3}}, Device::CPU),
            500.0f,
            500.0f,
            4.0f,
            3.0f,
            Tensor(),
            Tensor(),
            CameraModelType::PINHOLE,
            "preview.png",
            image_path,
            {},
            8,
            6,
            42);

        auto preview = camera.load_and_get_image(-1, 4, false, false);
        ASSERT_TRUE(preview.is_valid());
        ASSERT_EQ(preview.ndim(), 3);
        EXPECT_EQ(static_cast<int>(preview.shape()[1]), 3);
        EXPECT_EQ(static_cast<int>(preview.shape()[2]), 4);
        EXPECT_EQ(camera.image_width(), 8);
        EXPECT_EQ(camera.image_height(), 6);

        auto published = camera.load_and_get_image(-1, 4, false, true);
        ASSERT_TRUE(published.is_valid());
        EXPECT_EQ(camera.image_width(), 4);
        EXPECT_EQ(camera.image_height(), 3);

        std::filesystem::remove(image_path);
    }

    TEST(CameraImageLoadTest, NativeResolutionRgb8LoaderPreservesEightBitBytesAndChannelPolicy) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::TensorShape;

        for (const auto [width, height] : {
                 std::pair{1, 1}, std::pair{7, 1}, std::pair{1, 7},
                 std::pair{5, 2}, std::pair{7, 5}}) {
            SCOPED_TRACE(std::format("{}x{}", width, height));
            const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
            const auto stamp = std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count());
            const auto root = std::filesystem::temp_directory_path() /
                              ("lfs_gt_rgb8_native_" + stamp);
            std::filesystem::create_directories(root);

            std::vector<std::uint8_t> gray(pixel_count);
            std::vector<std::uint8_t> two_channel(pixel_count * 2);
            std::vector<std::uint8_t> rgb(pixel_count * 3);
            std::vector<std::uint8_t> rgba(pixel_count * 4);
            for (std::size_t index = 0; index < pixel_count; ++index) {
                gray[index] = static_cast<std::uint8_t>(11 + index);
                two_channel[index * 2] = static_cast<std::uint8_t>(21 + index);
                two_channel[index * 2 + 1] = static_cast<std::uint8_t>(101 + index);
                rgb[index * 3] = static_cast<std::uint8_t>(31 + index);
                rgb[index * 3 + 1] = static_cast<std::uint8_t>(111 + index);
                rgb[index * 3 + 2] = static_cast<std::uint8_t>(211 - index);
                rgba[index * 4] = static_cast<std::uint8_t>(41 + index);
                rgba[index * 4 + 1] = static_cast<std::uint8_t>(121 + index);
                rgba[index * 4 + 2] = static_cast<std::uint8_t>(221 - index);
                rgba[index * 4 + 3] = static_cast<std::uint8_t>(7 + index);
            }

            const auto gray_path = root / "gray.png";
            const auto two_path = root / "two.png";
            const auto rgb_path = root / "rgb.png";
            const auto rgba_path = root / "rgba.png";
            const auto jpeg_path = root / "rgb.jpg";
            ASSERT_NO_THROW(writeU8Image(gray_path, width, height, 1, gray));
            ASSERT_NO_THROW(writeU8Image(two_path, width, height, 2, two_channel));
            ASSERT_NO_THROW(writeU8Image(rgb_path, width, height, 3, rgb));
            ASSERT_NO_THROW(writeU8Image(rgba_path, width, height, 4, rgba));
            ASSERT_NO_THROW(writeU8Image(jpeg_path, width, height, 3, rgb));

            const auto loaded_rgb = lfs::core::load_image_rgb8_chw_native_resolution(rgb_path);
            const auto repeated_rgb = lfs::core::load_image_rgb8_chw_native_resolution(rgb_path);
            ASSERT_TRUE(loaded_rgb.is_valid());
            EXPECT_EQ(loaded_rgb.device(), Device::CPU);
            EXPECT_EQ(loaded_rgb.dtype(), DataType::UInt8);
            EXPECT_EQ(loaded_rgb.shape(), TensorShape({size_t{3}, static_cast<size_t>(height), static_cast<size_t>(width)}));
            EXPECT_TRUE(loaded_rgb.is_contiguous());
            EXPECT_TRUE(loaded_rgb.owns_memory());
            EXPECT_FALSE(loaded_rgb.is_view());
            EXPECT_EQ(loaded_rgb.stream(), nullptr);
            EXPECT_EQ(loaded_rgb.to_vector_uint8(), repeated_rgb.to_vector_uint8());

            const auto expect_channels = [&](const std::filesystem::path& path,
                                             const std::vector<std::uint8_t>& expected_r,
                                             const std::vector<std::uint8_t>& expected_g,
                                             const std::vector<std::uint8_t>& expected_b) {
                const auto loaded = lfs::core::load_image_rgb8_chw_native_resolution(path);
                const auto values = loaded.to_vector_uint8();
                ASSERT_EQ(values.size(), 3 * pixel_count);
                for (std::size_t index = 0; index < pixel_count; ++index) {
                    EXPECT_EQ(values[index], expected_r[index]);
                    EXPECT_EQ(values[pixel_count + index], expected_g[index]);
                    EXPECT_EQ(values[2 * pixel_count + index], expected_b[index]);
                }
            };

            expect_channels(gray_path, gray, gray, gray);
            std::vector<std::uint8_t> two_r(pixel_count);
            std::vector<std::uint8_t> two_g(pixel_count);
            std::vector<std::uint8_t> two_b(pixel_count);
            std::vector<std::uint8_t> rgb_r(pixel_count);
            std::vector<std::uint8_t> rgb_g(pixel_count);
            std::vector<std::uint8_t> rgb_b(pixel_count);
            std::vector<std::uint8_t> rgba_r(pixel_count);
            std::vector<std::uint8_t> rgba_g(pixel_count);
            std::vector<std::uint8_t> rgba_b(pixel_count);
            for (std::size_t index = 0; index < pixel_count; ++index) {
                two_r[index] = two_channel[index * 2];
                two_g[index] = two_channel[index * 2 + 1];
                two_b[index] = static_cast<std::uint8_t>(
                    (static_cast<std::uint16_t>(two_r[index]) + two_g[index]) / 2u);
                rgb_r[index] = rgb[index * 3];
                rgb_g[index] = rgb[index * 3 + 1];
                rgb_b[index] = rgb[index * 3 + 2];
                rgba_r[index] = rgba[index * 4];
                rgba_g[index] = rgba[index * 4 + 1];
                rgba_b[index] = rgba[index * 4 + 2];
            }
            expect_channels(two_path, two_r, two_g, two_b);
            expect_channels(rgb_path, rgb_r, rgb_g, rgb_b);
            expect_channels(rgba_path, rgba_r, rgba_g, rgba_b);

            const auto jpeg_first =
                lfs::core::load_image_rgb8_chw_native_resolution(jpeg_path).to_vector_uint8();
            const auto jpeg_second =
                lfs::core::load_image_rgb8_chw_native_resolution(jpeg_path).to_vector_uint8();
            EXPECT_EQ(jpeg_first, jpeg_second);
            EXPECT_THROW(
                (void)lfs::core::load_image_rgb8_chw_native_resolution(root / "missing.png"),
                std::runtime_error);

            std::filesystem::remove_all(root);
        }
    }

    TEST(SplitViewServiceTest, SharedCameraPoseHelperNormalizesSceneRotationAndAppliesVisualizerAxes) {
        const glm::mat3 world_to_camera = glm::mat3(1.0f);
        const glm::vec3 world_to_camera_translation(0.0f, 0.0f, 0.0f);

        glm::mat4 scene_transform(1.0f);
        scene_transform = glm::translate(scene_transform, glm::vec3(1.0f, 2.0f, 3.0f));
        scene_transform = glm::scale(scene_transform, glm::vec3(2.0f, 3.0f, 4.0f));

        const auto pose = lfs::rendering::visualizerCameraPoseFromDataWorldToCamera(
            world_to_camera,
            world_to_camera_translation,
            scene_transform);

        expectMat3Near(pose.rotation, lfs::rendering::DATA_TO_VISUALIZER_CAMERA_AXES);
        EXPECT_EQ(pose.translation, glm::vec3(1.0f, 2.0f, 3.0f));
    }

    // The projection switch reads the height and the pivot depth of the live viewport.
    Viewport viewportWithPivotDepth(const float height, const float depth) {
        Viewport viewport(1600, static_cast<size_t>(height));
        viewport.camera.setPivotViewDepth(depth);
        return viewport;
    }

    TEST_F(RenderingManagerEventsTest, OrthographicEnterSetsScaleFromCurrentFocal) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto settings = manager.getSettings();
        settings.focal_length_mm = 50.0f;
        manager.updateSettings(settings);

        constexpr float viewport_height = 900.0f;
        constexpr float distance_to_pivot = 7.5f;

        auto viewport = viewportWithPivotDepth(viewport_height, distance_to_pivot);
        manager.setOrthographic(true, viewport);
        const auto ortho_settings = manager.getSettings();
        ASSERT_TRUE(ortho_settings.orthographic);

        const float expected_scale = viewport_height /
                                     (2.0f * distance_to_pivot *
                                      std::tan(glm::radians(lfs::rendering::focalLengthToVFov(50.0f)) * 0.5f));
        EXPECT_NEAR(ortho_settings.ortho_scale, expected_scale, 1e-4f);
    }

    TEST_F(RenderingManagerEventsTest, OrthographicSelectionLeavesPanorama) {
        using Backend = lfs::rendering::GaussianRasterBackend;
        for (const auto backend : {Backend::ThreeDgs, Backend::ThreeDgut}) {
            for (const float height : {0.0f, 900.0f}) {
                screen::ScreenService manager_views;
                RenderingManager manager{manager_views};
                auto settings = manager.getSettings();
                settings.raster_backend = backend;
                settings.gut = lfs::rendering::isGutBackend(backend);
                manager.updateSettings(settings);
                auto event = lfs::core::events::ui::RenderSettingsChanged{};
                event.equirectangular = true;
                event.emit();

                const auto generation = app_store().render_settings_generation.get();
                auto viewport = viewportWithPivotDepth(height, 7.5f);
                manager.setOrthographic(true, viewport);
                const auto selected = manager.getSettings();
                EXPECT_GT(app_store().render_settings_generation.get(), generation);
                EXPECT_TRUE(selected.orthographic);
                EXPECT_FALSE(selected.equirectangular);
                EXPECT_EQ(selected.raster_backend, backend);
                EXPECT_EQ(selected.gut, lfs::rendering::isGutBackend(backend));
                EXPECT_FLOAT_EQ(selected.focal_length_mm, settings.focal_length_mm);
            }
        }
    }

    TEST_F(RenderingManagerEventsTest, PanoramaEventLeavesOrthographic) {
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto viewport = viewportWithPivotDepth(900.0f, 7.5f);
        manager.setOrthographic(true, viewport);
        const float scale = manager.getSettings().ortho_scale;
        const auto generation = app_store().render_settings_generation.get();
        auto event = lfs::core::events::ui::RenderSettingsChanged{};
        event.equirectangular = true;
        event.emit();
        EXPECT_GT(app_store().render_settings_generation.get(), generation);
        EXPECT_TRUE(manager.getSettings().equirectangular);
        EXPECT_FALSE(manager.getSettings().orthographic);
        EXPECT_FLOAT_EQ(manager.getSettings().ortho_scale, scale);
    }

    TEST_F(RenderingManagerEventsTest, UserProjectionChangesSelectRequestedProjection) {
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto viewport = viewportWithPivotDepth(900.0f, 7.5f);
        manager.setOrthographic(true, viewport);
        auto settings = manager.getSettings();
        settings.equirectangular = true;
        ASSERT_TRUE(manager.updateSettingsFromUser(settings));
        EXPECT_TRUE(manager.getSettings().equirectangular);
        EXPECT_FALSE(manager.getSettings().orthographic);

        settings = manager.getSettings();
        settings.orthographic = true;
        settings.ortho_scale = 73.0f;
        ASSERT_TRUE(manager.updateSettingsFromUser(settings));
        EXPECT_TRUE(manager.getSettings().orthographic);
        EXPECT_FALSE(manager.getSettings().equirectangular);
        EXPECT_FLOAT_EQ(manager.getSettings().ortho_scale, 73.0f);
        EXPECT_EQ(manager.getSettings().raster_backend, lfs::rendering::GaussianRasterBackend::ThreeDgs);
    }

    TEST_F(RenderingManagerEventsTest, DisablingOrthographicPreservesPanorama) {
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto event = lfs::core::events::ui::RenderSettingsChanged{};
        event.equirectangular = true;
        event.emit();
        const auto before = manager.getSettings();
        auto viewport = viewportWithPivotDepth(900.0f, 7.5f);
        manager.setOrthographic(false, viewport);
        const auto after = manager.getSettings();
        EXPECT_TRUE(after.equirectangular);
        EXPECT_FALSE(after.orthographic);
        EXPECT_FLOAT_EQ(after.ortho_scale, before.ortho_scale);
        EXPECT_EQ(after.raster_backend, before.raster_backend);
    }

    TEST_F(RenderingManagerEventsTest, RestoredConflictingProjectionUsesPanorama) {
        for (const auto backend : {lfs::rendering::GaussianRasterBackend::ThreeDgs,
                                   lfs::rendering::GaussianRasterBackend::ThreeDgut}) {
            for (const bool already_orthographic : {false, true}) {
                screen::ScreenService manager_views;
                RenderingManager manager{manager_views};
                auto viewport = viewportWithPivotDepth(900.0f, 7.5f);
                manager.setOrthographic(already_orthographic, viewport);
                auto saved = manager.getSettings();
                saved.orthographic = true;
                saved.equirectangular = true;
                saved.ortho_scale = 73.0f;
                saved.focal_length_mm = 35.0f;
                saved.raster_backend = backend;
                const auto json = project::renderSettingsToProjectJson(saved);
                const auto original_json = json.dump();
                auto restored = project::renderSettingsFromProjectJson(json, manager.getSettings());
                ASSERT_TRUE(restored);
                // Match the settings restoration used by the VIEW chapter.
                manager.updateSettings(*restored);
                const auto effective = manager.getSettings();
                EXPECT_TRUE(effective.equirectangular);
                EXPECT_FALSE(effective.orthographic);
                EXPECT_FLOAT_EQ(effective.ortho_scale, saved.ortho_scale);
                EXPECT_FLOAT_EQ(effective.focal_length_mm, saved.focal_length_mm);
                EXPECT_EQ(effective.raster_backend, lfs::rendering::GaussianRasterBackend::ThreeDgut);
                EXPECT_EQ(json.dump(), original_json);
                EXPECT_TRUE(json.at("orthographic").get<bool>());
                EXPECT_TRUE(json.at("equirectangular").get<bool>());

                // Subsequent split restoration applies the effective settings again.
                manager.updateSettings(effective);
                EXPECT_FALSE(manager.getSettings().orthographic);
                EXPECT_TRUE(manager.getSettings().equirectangular);
            }
        }
    }

    TEST_F(RenderingManagerEventsTest, RestoredValidProjectionsPreserveSavedSettings) {
        for (const auto backend : {lfs::rendering::GaussianRasterBackend::ThreeDgs,
                                   lfs::rendering::GaussianRasterBackend::ThreeDgut}) {
            for (const int projection : {0, 1, 2}) {
                screen::ScreenService manager_views;
                RenderingManager manager{manager_views};
                auto saved = manager.getSettings();
                saved.orthographic = projection == 1;
                saved.equirectangular = projection == 2;
                saved.ortho_scale = 73.0f;
                saved.focal_length_mm = 35.0f;
                saved.raster_backend = backend;
                const auto restored = project::renderSettingsFromProjectJson(
                    project::renderSettingsToProjectJson(saved));
                ASSERT_TRUE(restored);
                manager.updateSettings(*restored);
                const auto effective = manager.getSettings();
                EXPECT_EQ(effective.orthographic, saved.orthographic);
                EXPECT_EQ(effective.equirectangular, saved.equirectangular);
                EXPECT_FLOAT_EQ(effective.ortho_scale, saved.ortho_scale);
                EXPECT_FLOAT_EQ(effective.focal_length_mm, saved.focal_length_mm);
                EXPECT_EQ(effective.raster_backend, restored->raster_backend);
            }
        }
    }

    TEST_F(RenderingManagerEventsTest, UserSettingsPreserveUnchangedProjection) {
        for (const int projection : {0, 1, 2}) {
            screen::ScreenService manager_views;
            RenderingManager manager{manager_views};
            auto settings = manager.getSettings();
            settings.orthographic = projection == 1;
            settings.equirectangular = projection == 2;
            settings.ortho_scale = 73.0f;
            manager.updateSettings(settings);
            const auto before = manager.getSettings();

            settings = before;
            settings.show_grid = !settings.show_grid;
            ASSERT_TRUE(manager.updateSettingsFromUser(settings));
            const auto after = manager.getSettings();
            EXPECT_EQ(after.orthographic, before.orthographic);
            EXPECT_EQ(after.equirectangular, before.equirectangular);
            EXPECT_FLOAT_EQ(after.ortho_scale, before.ortho_scale);
            EXPECT_FLOAT_EQ(after.focal_length_mm, before.focal_length_mm);
            EXPECT_EQ(after.raster_backend, before.raster_backend);
        }
    }

    TEST_F(RenderingManagerEventsTest, OrthographicLeaveKeepsFocalLength) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto settings = manager.getSettings();
        settings.focal_length_mm = 35.0f;
        manager.updateSettings(settings);

        auto viewport = viewportWithPivotDepth(900.0f, 7.5f);
        manager.setOrthographic(true, viewport);
        manager.setOrthographic(false, viewport);
        const auto after_round_trip = manager.getSettings();
        ASSERT_FALSE(after_round_trip.orthographic);
        EXPECT_FLOAT_EQ(after_round_trip.focal_length_mm, 35.0f);

        manager.setOrthographic(true, viewport);
        settings = manager.getSettings();
        ASSERT_TRUE(settings.orthographic);
        settings.ortho_scale *= std::pow(1.1f, 20.0f);
        manager.updateSettings(settings);

        manager.setOrthographic(false, viewport);
        const auto after_zoom = manager.getSettings();
        ASSERT_FALSE(after_zoom.orthographic);
        EXPECT_FLOAT_EQ(after_zoom.focal_length_mm, 35.0f);
    }

    TEST(SplitViewServiceTest, CurrentSceneTransformUsesIdentityForMultipleVisiblePointClouds) {
        SceneManager manager;
        auto& scene = manager.getScene();

        const auto left_parent = scene.addGroup("LeftParent");
        const auto right_parent = scene.addGroup("RightParent");

        scene.setNodeTransform(
            "LeftParent",
            glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        scene.setNodeTransform(
            "RightParent",
            glm::translate(glm::mat4(1.0f), glm::vec3(-4.0f, 5.0f, 6.0f)));

        scene.addPointCloud("LeftCloud", makeTestPointCloud(), left_parent);
        scene.addPointCloud("RightCloud", makeTestPointCloud(), right_parent);

        EXPECT_EQ(
            detail::currentSceneTransform(&manager, -1),
            lfs::rendering::dataWorldTransformToVisualizerWorld(glm::mat4(1.0f)));
    }

    TEST_F(SceneManagerRenderStateTest, DatasetReadyStateKeepsVisiblePointCloudWhenTrainingModelIsEmpty) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::Dataset);

        auto& scene = manager.getScene();
        const auto dataset_id = scene.addGroup("Dataset");

        auto means_empty = lfs::core::Tensor::zeros({size_t{0}, size_t{3}}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        auto sh0_empty = lfs::core::Tensor::zeros({size_t{0}, size_t{1}, size_t{3}}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        auto shN_empty = lfs::core::Tensor::zeros({size_t{0}, size_t{3}, size_t{3}}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        auto scaling_empty = lfs::core::Tensor::zeros({size_t{0}, size_t{3}}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        auto rotation_empty = lfs::core::Tensor::zeros({size_t{0}, size_t{4}}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        auto opacity_empty = lfs::core::Tensor::zeros({size_t{0}, size_t{1}}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        scene.addSplat(
            "Model",
            std::make_unique<lfs::core::SplatData>(
                1,
                std::move(means_empty),
                std::move(sh0_empty),
                std::move(shN_empty),
                std::move(scaling_empty),
                std::move(rotation_empty),
                std::move(opacity_empty),
                1.0f),
            dataset_id);
        scene.setTrainingModelNode("Model");

        auto means = lfs::core::Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{1}, size_t{3}}, lfs::core::Device::CPU);
        auto colors = lfs::core::Tensor::from_vector({1.0f, 0.0f, 0.0f}, {size_t{1}, size_t{3}}, lfs::core::Device::CPU);
        scene.addPointCloud("PointCloud", std::make_shared<lfs::core::PointCloud>(std::move(means), std::move(colors)), dataset_id);

        const auto state = manager.buildRenderState();
        ASSERT_NE(state.combined_model, nullptr);
        EXPECT_TRUE(state.combined_model->means_raw().is_valid());
        EXPECT_EQ(state.combined_model->size(), 0u);
        ASSERT_NE(state.point_cloud, nullptr);
        EXPECT_EQ(state.point_cloud->size(), 1);
        EXPECT_EQ(state.point_cloud_transform,
                  lfs::rendering::dataWorldTransformToVisualizerWorld(glm::mat4(1.0f)));
    }

    TEST_F(SceneManagerRenderStateTest, HiddenDatasetTrainingModelStaysResidentAndIsCulledByMask) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::Dataset);

        auto& scene = manager.getScene();
        scene.addSplat("Model", makeTestSplat(0.0f));
        scene.setTrainingModelNode("Model");

        scene.setNodeVisibility("Model", false);

        const auto state = manager.buildRenderState();
        ASSERT_NE(state.combined_model, nullptr);
        EXPECT_EQ(state.combined_model->size(), 1u);
        EXPECT_EQ(state.visible_splat_count, 0u);
        ASSERT_EQ(state.node_visibility_mask.size(), 1u);
        EXPECT_FALSE(state.node_visibility_mask[0]);
        EXPECT_EQ(manager.getModelForRendering(), state.combined_model);
    }

    TEST_F(SceneManagerRenderStateTest, VisibleSelectionMaskIsCachedForUnchangedGenerations) {
        SceneManager manager;
        auto& scene = manager.getScene();

        scene.addSplat("Visible", makeTwoPointTestSplat(0.0f, 1.0f));
        scene.addSplat("Hidden", makeTestSplat(2.0f));
        scene.setNodeVisibility("Hidden", false);
        scene.setSelection({0});

        const auto first = scene.getVisibleSelectionMask();
        const auto second = scene.getVisibleSelectionMask();

        ASSERT_NE(first, nullptr);
        ASSERT_NE(second, nullptr);
        EXPECT_EQ(first.get(), second.get());
    }

    TEST_F(SceneManagerRenderStateTest, PointCloudTransformIsTrackedSeparatelyFromModelTransforms) {
        SceneManager manager;
        auto& scene = manager.getScene();

        scene.addPointCloud("PointCloud", makeTestPointCloud());
        scene.setNodeTransform(
            "PointCloud",
            glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, -2.0f, 5.0f)));

        const auto state = manager.buildRenderState();
        ASSERT_NE(state.point_cloud, nullptr);
        EXPECT_TRUE(state.model_transforms.empty());
        expectVisualizerTranslationFromData(state.point_cloud_transform, {3.0f, -2.0f, 5.0f});
    }

    TEST_F(SceneManagerRenderStateTest, VisiblePointCloudDoesNotPolluteModelTransformArray) {
        SceneManager manager;
        auto& scene = manager.getScene();

        scene.addPointCloud("PointCloud", makeTestPointCloud());
        scene.setNodeTransform(
            "PointCloud",
            glm::translate(glm::mat4(1.0f), glm::vec3(9.0f, 8.0f, 7.0f)));
        scene.addSplat("Model", makeTestSplat(0.0f));
        scene.setNodeTransform(
            "Model",
            glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));

        const auto state = manager.buildRenderState();
        ASSERT_EQ(state.model_transforms.size(), 1u);
        expectVisualizerTranslationFromData(state.model_transforms[0], {1.0f, 2.0f, 3.0f});
    }

    TEST_F(SceneManagerRenderStateTest, MultipleVisiblePointCloudsAreMergedAcrossParentTransforms) {
        SceneManager manager;
        auto& scene = manager.getScene();

        const auto left_parent = scene.addGroup("LeftParent");
        const auto right_parent = scene.addGroup("RightParent");

        scene.setNodeTransform(
            "LeftParent",
            glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        scene.setNodeTransform(
            "RightParent",
            glm::translate(glm::mat4(1.0f), glm::vec3(-4.0f, 5.0f, 6.0f)));

        auto left_means = lfs::core::Tensor::from_vector(
            {0.0f, 0.0f, 0.0f,
             1.0f, 0.0f, 0.0f},
            {size_t{2}, size_t{3}},
            lfs::core::Device::CPU);
        auto left_colors = lfs::core::Tensor::from_vector(
            {1.0f, 0.0f, 0.0f,
             0.0f, 1.0f, 0.0f},
            {size_t{2}, size_t{3}},
            lfs::core::Device::CPU);
        scene.addPointCloud(
            "LeftCloud",
            std::make_shared<lfs::core::PointCloud>(std::move(left_means), std::move(left_colors)),
            left_parent);

        auto right_means = lfs::core::Tensor::from_vector(
            {0.0f, 1.0f, 0.0f},
            {size_t{1}, size_t{3}},
            lfs::core::Device::CPU);
        auto right_colors = lfs::core::Tensor::from_vector(
            {0.0f, 0.0f, 1.0f},
            {size_t{1}, size_t{3}},
            lfs::core::Device::CPU);
        scene.addPointCloud(
            "RightCloud",
            std::make_shared<lfs::core::PointCloud>(std::move(right_means), std::move(right_colors)),
            right_parent);

        const auto state = manager.buildRenderState();
        ASSERT_NE(state.point_cloud, nullptr);
        EXPECT_EQ(state.point_cloud->size(), 3);
        EXPECT_TRUE(state.model_transforms.empty());
        EXPECT_EQ(state.point_cloud_transform,
                  lfs::rendering::dataWorldTransformToVisualizerWorld(glm::mat4(1.0f)));
        ASSERT_EQ(state.point_cloud_model_transforms.size(), 2u);
        ASSERT_NE(state.point_cloud_transform_indices, nullptr);

        auto means_cpu = state.point_cloud->means.cpu();
        auto acc = means_cpu.accessor<float, 2>();
        auto indices_cpu = state.point_cloud_transform_indices->cpu().contiguous();
        const int* idx_ptr = indices_cpu.ptr<int>();
        auto world_point = [&](size_t row) {
            const glm::mat4& xform = state.point_cloud_model_transforms.at(static_cast<size_t>(idx_ptr[row]));
            const glm::vec4 vis_p = xform * glm::vec4(acc(row, 0), acc(row, 1), acc(row, 2), 1.0f);
            // Convert visualizer world back to data world (dataWorldTransformToVisualizerWorld is self-inverse).
            return glm::vec3(lfs::rendering::dataWorldTransformToVisualizerWorld(glm::mat4(1.0f)) * vis_p);
        };
        const glm::vec3 p0 = world_point(0);
        const glm::vec3 p1 = world_point(1);
        const glm::vec3 p2 = world_point(2);
        EXPECT_FLOAT_EQ(p0.x, 1.0f);
        EXPECT_FLOAT_EQ(p0.y, 2.0f);
        EXPECT_FLOAT_EQ(p0.z, 3.0f);
        EXPECT_FLOAT_EQ(p1.x, 2.0f);
        EXPECT_FLOAT_EQ(p1.y, 2.0f);
        EXPECT_FLOAT_EQ(p1.z, 3.0f);
        EXPECT_FLOAT_EQ(p2.x, -4.0f);
        EXPECT_FLOAT_EQ(p2.y, 6.0f);
        EXPECT_FLOAT_EQ(p2.z, 6.0f);
    }

    TEST_F(SceneManagerRenderStateTest, MultipleVisiblePointCloudMergeRefreshesWhenSourceDataChanges) {
        SceneManager manager;
        auto& scene = manager.getScene();

        const auto left_parent = scene.addGroup("LeftParent");
        const auto right_parent = scene.addGroup("RightParent");

        auto left_point_cloud = std::make_shared<lfs::core::PointCloud>(
            lfs::core::Tensor::from_vector(
                {0.0f, 0.0f, 0.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU),
            lfs::core::Tensor::from_vector(
                {1.0f, 0.0f, 0.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU));
        auto right_point_cloud = std::make_shared<lfs::core::PointCloud>(
            lfs::core::Tensor::from_vector(
                {1.0f, 1.0f, 1.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU),
            lfs::core::Tensor::from_vector(
                {0.0f, 1.0f, 0.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU));

        scene.addPointCloud("LeftCloud", left_point_cloud, left_parent);
        scene.addPointCloud("RightCloud", right_point_cloud, right_parent);

        const auto initial_state = manager.buildRenderState();
        ASSERT_NE(initial_state.point_cloud, nullptr);
        ASSERT_EQ(initial_state.point_cloud->size(), 2);

        right_point_cloud->means = lfs::core::Tensor::from_vector(
            {10.0f, 20.0f, 30.0f},
            {size_t{1}, size_t{3}},
            lfs::core::Device::CPU);

        const auto updated_state = manager.buildRenderState();
        ASSERT_NE(updated_state.point_cloud, nullptr);
        ASSERT_EQ(updated_state.point_cloud->size(), 2);

        auto means_cpu = updated_state.point_cloud->means.cpu();
        auto acc = means_cpu.accessor<float, 2>();
        EXPECT_FLOAT_EQ(acc(0, 0), 0.0f);
        EXPECT_FLOAT_EQ(acc(0, 1), 0.0f);
        EXPECT_FLOAT_EQ(acc(0, 2), 0.0f);
        EXPECT_FLOAT_EQ(acc(1, 0), 10.0f);
        EXPECT_FLOAT_EQ(acc(1, 1), 20.0f);
        EXPECT_FLOAT_EQ(acc(1, 2), 30.0f);
    }

    TEST_F(SceneManagerRenderStateTest, MultipleVisiblePointCloudMergeRefreshesWhenSourceTensorChangesInPlace) {
        SceneManager manager;
        auto& scene = manager.getScene();

        const auto left_parent = scene.addGroup("LeftParent");
        const auto right_parent = scene.addGroup("RightParent");

        auto left_point_cloud = std::make_shared<lfs::core::PointCloud>(
            lfs::core::Tensor::from_vector(
                {0.0f, 0.0f, 0.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU),
            lfs::core::Tensor::from_vector(
                {1.0f, 0.0f, 0.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU));
        auto right_point_cloud = std::make_shared<lfs::core::PointCloud>(
            lfs::core::Tensor::from_vector(
                {1.0f, 1.0f, 1.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU),
            lfs::core::Tensor::from_vector(
                {0.0f, 1.0f, 0.0f},
                {size_t{1}, size_t{3}},
                lfs::core::Device::CPU));

        scene.addPointCloud("LeftCloud", left_point_cloud, left_parent);
        scene.addPointCloud("RightCloud", right_point_cloud, right_parent);

        const auto initial_state = manager.buildRenderState();
        ASSERT_NE(initial_state.point_cloud, nullptr);
        ASSERT_EQ(initial_state.point_cloud->size(), 2);

        right_point_cloud->means.copy_(lfs::core::Tensor::from_vector(
            {7.0f, 8.0f, 9.0f},
            {size_t{1}, size_t{3}},
            lfs::core::Device::CPU));

        const auto updated_state = manager.buildRenderState();
        ASSERT_NE(updated_state.point_cloud, nullptr);
        ASSERT_EQ(updated_state.point_cloud->size(), 2);

        auto means_cpu = updated_state.point_cloud->means.cpu();
        auto acc = means_cpu.accessor<float, 2>();
        EXPECT_FLOAT_EQ(acc(0, 0), 0.0f);
        EXPECT_FLOAT_EQ(acc(0, 1), 0.0f);
        EXPECT_FLOAT_EQ(acc(0, 2), 0.0f);
        EXPECT_FLOAT_EQ(acc(1, 0), 7.0f);
        EXPECT_FLOAT_EQ(acc(1, 1), 8.0f);
        EXPECT_FLOAT_EQ(acc(1, 2), 9.0f);
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonRendersFromOwnedNodeModelsWithoutCombinedPrep) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);

        auto& scene = manager.getScene();
        const auto left_id = scene.addSplat("left", makeTestSplat(0.0f, 3));
        const auto right_id = scene.addSplat("right", makeTestSplat(1.0f, 3));
        scene.getNodeById(left_id)->model->set_active_sh_degree(1);
        scene.getNodeById(right_id)->model->set_active_sh_degree(2);
        scene.setNodeTransform(
            left_id, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        scene.setNodeTransform(
            right_id, glm::translate(glm::mat4(1.0f), glm::vec3(-4.0f, 5.0f, 6.0f)));

        EXPECT_FALSE(scene.hasPreparedCombinedModel());
        EXPECT_FALSE(scene.combinedModelBuildPending());

        RenderSettings settings;
        settings.split_view_mode = SplitViewMode::NodeComparison;
        settings.split_position = 0.35f;
        settings.show_rings = true;
        settings.depth_filter_enabled = true;
        settings.depth_filter_min = {-1.0f, -1.0f, -1.0f};
        settings.depth_filter_max = {1.0f, 1.0f, 1.0f};

        Viewport viewport(640, 480);
        const auto scene_state = manager.buildRenderState({.metadata_only = true});
        EXPECT_EQ(scene_state.combined_model, nullptr);
        EXPECT_EQ(scene_state.transform_indices, nullptr);
        EXPECT_EQ(scene_state.selection_mask, nullptr);
        EXPECT_FALSE(scene.hasPreparedCombinedModel());
        EXPECT_FALSE(scene.combinedModelBuildPending());

        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = nullptr,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
            .viewport_pos = {0, 0},
        };

        const auto* const left_node = scene.getNodeById(left_id);
        const auto* const right_node = scene.getNodeById(right_id);
        ASSERT_NE(left_node, nullptr);
        ASSERT_NE(right_node, nullptr);
        ASSERT_NE(left_node->model, nullptr);
        ASSERT_NE(right_node->model, nullptr);

        for (size_t i = 0; i < 2; ++i) {

            auto scoped_state = scene_state;
            const auto& node = i == 0 ? *left_node : *right_node;
            // The Vulkan path starts with the full scene request, then replaces
            // its transform array with the owned node's single world transform.
            // Aggregate SH limits must not survive that replacement.
            auto request = buildViewportRenderRequest(
                ctx, {320, 480}, &viewport,
                i == 0 ? SplitViewPanelId::Left : SplitViewPanelId::Right,
                {static_cast<int>(i) * 320, 0}, ctx.render_size);
            ASSERT_EQ(request.scene.node_active_sh_degrees, (std::vector<int>{1, 2}));
            ASSERT_EQ(request.scene.model_transforms->size(), 2u);
            applyNodeComparisonNodeScope(
                request.scene, request.filters, request.overlay, ctx, node, static_cast<int>(i));
            const std::vector<glm::mat4> transforms{scene_coords::nodeVisualizerWorldTransform(scene, node.id)};
            request.scene.model_transforms = &transforms;
            EXPECT_EQ(request.scene.model_transforms->size(), 1u);
            EXPECT_EQ(request.scene.transform_indices, nullptr);
            EXPECT_TRUE(request.scene.node_visibility_mask.empty());
            EXPECT_TRUE(request.scene.node_active_sh_degrees.empty());
            EXPECT_EQ(node.model->get_active_sh_degree(), static_cast<int>(i) + 1);
            EXPECT_EQ(scene_state.node_active_sh_degrees, (std::vector<int>{1, 2}));
            scopeSceneRenderStateToVisibleSplatNode(
                scoped_state, scene, node, static_cast<int>(i), scene_coords::nodeVisualizerWorldTransform(scene, node.id));
            EXPECT_EQ(scoped_state.node_active_sh_degrees,
                      std::vector<int>{static_cast<int>(i) + 1});
        }

        EXPECT_FALSE(scene.hasPreparedCombinedModel());
        EXPECT_EQ(scene.getVisibleNodeIndex(left_id), 0);
        EXPECT_EQ(scene.getVisibleNodeIndex(right_id), 1);
    }

    TEST_F(SceneManagerRenderStateTest, EditHandoffInvalidatesViewportDespitePreservingModelAddress) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::Dataset);
        auto& scene = manager.getScene();
        scene.addSplat("Model", makeTestSplat(0.0f));
        scene.setTrainingModelNode("Model");

        ViewportFrameLifecycleService lifecycle;
        ViewportArtifactService artifacts;
        const auto observe = [&] {
            return lifecycle.handleModelChange(
                reinterpret_cast<size_t>(manager.getModelForRendering()), artifacts,
                manager.hasDataset() ? ViewportFrameLifecycleService::ModelSource::Training
                                     : ViewportFrameLifecycleService::ModelSource::Scene);
        };
        const auto* training_model = manager.getModelForRendering();
        ASSERT_NE(training_model, nullptr);
        EXPECT_TRUE(observe().changed);
        EXPECT_FALSE(observe().changed);
        const auto generation = artifacts.artifactGeneration();

        manager.switchToEditMode();

        ASSERT_FALSE(manager.hasDataset());
        ASSERT_EQ(manager.getModelForRendering(), training_model);
        const auto handoff = observe();
        EXPECT_TRUE(handoff.changed);
        EXPECT_EQ(handoff.previous_model_ptr, reinterpret_cast<size_t>(training_model));
        EXPECT_GT(artifacts.artifactGeneration(), generation);
        EXPECT_FALSE(observe().changed);
    }

    TEST_F(SceneManagerRenderStateTest, SwitchToEditModeNodeComparisonScopesCropAndSelectionToOwnedNodes) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::Dataset);

        auto& scene = manager.getScene();
        scene.addSplat("Model", makeTestSplat(0.0f));
        scene.setTrainingModelNode("Model");

        manager.switchToEditMode();
        const auto trained_id = scene.getNodeIdByName("Trained Model");
        const auto bike_id = scene.addSplat("bike", makeTwoPointTestSplat(1.0f, 1.5f));

        const auto cropbox_id = scene.getOrCreateCropBoxForSplat(trained_id);
        auto* cropbox = scene.getCropBoxData(cropbox_id);
        ASSERT_NE(cropbox, nullptr);
        cropbox->min = {-1.0f, -1.0f, -1.0f};
        cropbox->max = {1.0f, 1.0f, 1.0f};
        cropbox->enabled = true;

        scene.setSelection({0});

        auto scene_state = manager.buildRenderState({.metadata_only = true});
        EXPECT_EQ(scene_state.combined_model, nullptr);
        EXPECT_EQ(scene_state.transform_indices, nullptr);
        EXPECT_TRUE(scene_state.has_selection);
        scene_state.selected_node_mask = {true, false};

        Tensor transient_selection =
            Tensor::zeros({size_t{3}}, Device::CPU, DataType::Bool);

        RenderSettings settings;
        settings.split_view_mode = SplitViewMode::NodeComparison;
        settings.split_position = 0.4f;
        settings.show_rings = true;
        settings.depth_filter_enabled = true;
        settings.depth_filter_min = {-2.0f, -2.0f, -2.0f};
        settings.depth_filter_max = {2.0f, 2.0f, 2.0f};
        settings.desaturate_unselected = true;

        Viewport viewport(640, 480);
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = nullptr,
            .scene_state = std::move(scene_state),
            .settings = settings,
            .render_size = {640, 480},
            .viewport_pos = {0, 0},
            .cursor_preview =
                {.active = true,
                 .x = 32.0f,
                 .y = 24.0f,
                 .radius = 10.0f,
                 .add_mode = true,
                 .selection_tensor = &transient_selection,
                 .preview_selection = &transient_selection,
                 .focused_gaussian_id = 0,
                 .selection_mode = SelectionPreviewMode::Rings},
        };

        const auto* const trained = scene.getNodeById(trained_id);
        const auto* const bike = scene.getNodeById(bike_id);
        ASSERT_NE(trained, nullptr);
        ASSERT_NE(bike, nullptr);

        auto left = buildViewportRenderRequest(ctx, ctx.render_size, &viewport);
        auto right = buildViewportRenderRequest(ctx, ctx.render_size, &viewport);
        left.scene = {};
        right.scene = {};
        applyNodeComparisonNodeScope(left.scene, left.filters, left.overlay, ctx, *trained, 0);
        applyNodeComparisonNodeScope(right.scene, right.filters, right.overlay, ctx, *bike, 1);

        ASSERT_TRUE(left.filters.crop_region.has_value());
        EXPECT_EQ(left.filters.crop_region->parent_node_index, 0);
        EXPECT_FALSE(right.filters.crop_region.has_value());

        ASSERT_NE(left.overlay.emphasis.mask, nullptr);
        EXPECT_EQ(left.overlay.emphasis.mask->numel(), 1u);
        ASSERT_NE(right.overlay.emphasis.mask, nullptr);
        EXPECT_EQ(right.overlay.emphasis.mask->numel(), 2u);

        ASSERT_EQ(left.overlay.emphasis.emphasized_node_mask.size(), 1u);
        EXPECT_TRUE(left.overlay.emphasis.emphasized_node_mask[0]);
        ASSERT_EQ(right.overlay.emphasis.emphasized_node_mask.size(), 1u);
        EXPECT_FALSE(right.overlay.emphasis.emphasized_node_mask[0]);
        EXPECT_TRUE(left.overlay.emphasis.dim_non_emphasized);
        EXPECT_TRUE(right.overlay.emphasis.dim_non_emphasized);
        EXPECT_TRUE(left.overlay.cursor.enabled);
        ASSERT_NE(left.overlay.emphasis.transient_mask.mask, nullptr);
        EXPECT_EQ(left.overlay.emphasis.transient_mask.mask->numel(), 1u);
        ASSERT_NE(right.overlay.emphasis.transient_mask.mask, nullptr);
        EXPECT_EQ(right.overlay.emphasis.transient_mask.mask->numel(), 2u);
        EXPECT_EQ(left.overlay.emphasis.focused_gaussian_id, 0);
        EXPECT_EQ(right.overlay.emphasis.focused_gaussian_id, -1);

        EXPECT_EQ(scene.getVisibleNodeIndex(trained_id), 0);
        EXPECT_EQ(scene.getVisibleNodeIndex(bike_id), 1);
    }

    TEST_F(SceneManagerRenderStateTest, VisibleCountDoesNotBuildAnAggregate) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto left = scene.addSplat("left", makeTestSplat(0.0f));
        const auto right = scene.addSplat("right", makeTwoPointTestSplat(1.0f, 2.0f));
        scene.getNodeById(right)->model->deleted() =
            lfs::core::Tensor::from_vector({1.0f, 0.0f}, {size_t{2}}, lfs::core::Device::GPU)
                .to(lfs::core::DataType::Bool);
        EXPECT_EQ(scene.getVisibleGaussianCount(), 2u);
        EXPECT_FALSE(scene.hasPreparedCombinedModel());
        EXPECT_FALSE(scene.combinedModelBuildPending());
        scene.setNodeVisibility(left, false);
        EXPECT_EQ(scene.getVisibleGaussianCount(), 1u);
        EXPECT_FALSE(scene.hasPreparedCombinedModel());
    }

    TEST_F(SceneManagerRenderStateTest, ComparisonReleasesRedundantAggregateAndPreservesOwnedModels) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto left = scene.addSplat("left", makeTestSplat(0.0f));
        const auto right = scene.addSplat("right", makeTestSplat(1.0f));
        scene.setSelection({1});
        ASSERT_NE(scene.getCombinedModel(), nullptr);
        ASSERT_NE(scene.peekTransformIndices(), nullptr);
        scene.discardUnconsolidatedModelCache();
        EXPECT_EQ(scene.peekCombinedModel(), nullptr);
        EXPECT_EQ(scene.peekTransformIndices(), nullptr);
        ASSERT_NE(scene.getNodeById(left)->model, nullptr);
        ASSERT_NE(scene.getNodeById(right)->model, nullptr);
        ASSERT_NE(scene.selectionMaskSliceForNode(right), nullptr);
        EXPECT_TRUE(scene.hasSelection());
        // Returning to a mode that needs the aggregate can reconstruct it.
        ASSERT_NE(scene.getCombinedModel(), nullptr);
        EXPECT_EQ(scene.getCombinedModel()->size(), 2u);
        scene.consolidateNodeModels();
        const auto* consolidated = scene.peekCombinedModel();
        ASSERT_NE(consolidated, nullptr);
        scene.discardUnconsolidatedModelCache();
        EXPECT_EQ(scene.peekCombinedModel(), consolidated);
    }

    TEST_F(SceneManagerRenderStateTest, AggregateSnapshotSurvivesRebuildAndMetadataQueries) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        scene.addSplat("left", makeTestSplat(0.0f));
        scene.addSplat("right", makeTestSplat(1.0f));
        const auto original = manager.buildRenderState();
        ASSERT_NE(original.owned_combined_model, nullptr);
        ASSERT_EQ(original.owned_combined_model.get(), original.combined_model);
        ASSERT_NE(original.transform_indices, nullptr);
        scene.addSplat("third", makeTestSplat(2.0f));
        const auto* replacement = scene.getCurrentCombinedModel();
        ASSERT_NE(replacement, nullptr);
        EXPECT_NE(replacement, original.combined_model);
        EXPECT_EQ(replacement->size(), 3u);
        const auto metadata = manager.buildRenderState({.metadata_only = true});
        EXPECT_EQ(metadata.owned_combined_model, nullptr);
        const auto current = manager.buildRenderState();
        EXPECT_EQ(current.combined_model, replacement);
        EXPECT_EQ(current.owned_combined_model.get(), replacement);
        EXPECT_EQ(original.combined_model->size(), 2u);
        EXPECT_EQ(original.transform_indices->numel(), 2u);
        EXPECT_EQ(original.model_transforms.size(), 2u);
    }

    TEST_F(SceneManagerRenderStateTest, AggregateSnapshotSurvivesCacheDiscardUntilReleased) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        scene.addSplat("left", makeTestSplat(0.0f));
        scene.addSplat("right", makeTestSplat(1.0f));
        auto retained = manager.buildRenderState();
        ASSERT_NE(retained.owned_combined_model, nullptr);
        std::weak_ptr<const core::SplatData> aggregate = retained.owned_combined_model;
        scene.discardUnconsolidatedModelCache();
        EXPECT_EQ(scene.peekCombinedModel(), nullptr);
        EXPECT_EQ(manager.buildRenderState({.metadata_only = true}).combined_model, nullptr);
        ASSERT_FALSE(aggregate.expired());
        EXPECT_EQ(retained.combined_model->size(), 2u);
        retained = {};
        EXPECT_TRUE(aggregate.expired());
    }

    TEST_F(SceneManagerRenderStateTest, SceneClearReleasesCachedAggregateWithoutAnotherRender) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        scene.addSplat("left", makeTestSplat(0.0f));
        scene.addSplat("right", makeTestSplat(1.0f));
        std::weak_ptr<const core::SplatData> aggregate;
        {
            const auto state = manager.buildRenderState();
            ASSERT_NE(state.owned_combined_model, nullptr);
            aggregate = state.owned_combined_model;
        }
        ASSERT_FALSE(aggregate.expired());
        ASSERT_TRUE(manager.clear());
        EXPECT_TRUE(aggregate.expired());
        EXPECT_EQ(manager.buildRenderState().combined_model, nullptr);
    }

    TEST_F(SceneManagerRenderStateTest, ReturnedAggregateSnapshotSurvivesSceneClear) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        scene.addSplat("left", makeTestSplat(0.0f));
        scene.addSplat("right", makeTestSplat(1.0f));
        auto retained = manager.buildRenderState();
        ASSERT_NE(retained.owned_combined_model, nullptr);
        std::weak_ptr<const core::SplatData> aggregate = retained.owned_combined_model;
        ASSERT_TRUE(manager.clear());
        ASSERT_FALSE(aggregate.expired());
        EXPECT_EQ(retained.combined_model->size(), 2u);
        retained = {};
        EXPECT_TRUE(aggregate.expired());
    }

    TEST_F(SceneManagerRenderStateTest, SingleNodeAndMetadataSnapshotsDoNotOwnAnAggregate) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto id = scene.addSplat("single", makeTestSplat(0.0f));
        const auto single = manager.buildRenderState();
        EXPECT_EQ(single.combined_model, scene.getNodeById(id)->model.get());
        EXPECT_EQ(single.owned_combined_model, nullptr);
        EXPECT_EQ(scene.sharePreparedCombinedModel(), nullptr);
        const auto metadata = manager.buildRenderState({.metadata_only = true});
        EXPECT_EQ(metadata.combined_model, nullptr);
        EXPECT_EQ(metadata.owned_combined_model, nullptr);
    }

    TEST_F(SceneManagerRenderStateTest, DiscardingTheAggregateFreesItOnceSnapshotsAreGone) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        scene.addSplat("left", makeTestSplat(0.0f));
        scene.addSplat("right", makeTestSplat(1.0f));
        std::weak_ptr<const core::SplatData> aggregate;
        {
            const auto state = manager.buildRenderState();
            ASSERT_NE(state.owned_combined_model, nullptr);
            aggregate = state.owned_combined_model;
        }
        // Imports discard the aggregate to free its memory before allocating the next one;
        // the manager's own snapshot cache must not keep it alive.
        scene.discardUnconsolidatedModelCache();
        EXPECT_TRUE(aggregate.expired());
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonMetadataCacheIsDistinctFromFullCombinedState) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        scene.addSplat("left", makeTestSplat(0.0f));
        scene.addSplat("right", makeTestSplat(1.0f));

        const auto metadata = manager.buildRenderState({.metadata_only = true});
        EXPECT_EQ(metadata.combined_model, nullptr);
        EXPECT_EQ(metadata.transform_indices, nullptr);
        EXPECT_FALSE(scene.hasPreparedCombinedModel());

        const auto full = manager.buildRenderState();
        ASSERT_NE(full.combined_model, nullptr);
        EXPECT_NE(full.transform_indices, nullptr);
        EXPECT_TRUE(scene.hasPreparedCombinedModel());

        const auto metadata_again = manager.buildRenderState({.metadata_only = true});
        EXPECT_EQ(metadata_again.combined_model, nullptr);
        EXPECT_EQ(metadata_again.transform_indices, nullptr);
        EXPECT_EQ(metadata_again.selection_mask, nullptr);
        EXPECT_TRUE(scene.hasPreparedCombinedModel());
        EXPECT_FALSE(scene.combinedModelBuildPending());
    }

    TEST_F(SceneManagerRenderStateTest, ActiveShChangesRefreshFullAndMetadataSnapshots) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto id = scene.addSplat("model", makeTestSplat(0.0f, 3));
        auto* model = scene.getNodeById(id)->model.get();
        for (const bool metadata_only : {false, true}) {
            model->set_active_sh_degree(1);
            const auto before = manager.buildRenderState({.metadata_only = metadata_only});
            EXPECT_EQ(before.node_active_sh_degrees, std::vector<int>{1});
            model->set_active_sh_degree(2);
            const auto after = manager.buildRenderState({.metadata_only = metadata_only});
            EXPECT_EQ(after.node_active_sh_degrees, std::vector<int>{2});
            EXPECT_EQ(after.combined_model, metadata_only ? nullptr : model);
        }
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonPivotSamplesClickedOwnedNode) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto left_id = scene.addSplat("left", makeTestSplat(0.0f));
        const auto right_id = scene.addSplat("right", makeTestSplat(1.0f));

        const auto left = resolveNodeComparisonDepthSample(scene, 0, SplitViewPanelId::Left);
        const auto right = resolveNodeComparisonDepthSample(scene, 0, SplitViewPanelId::Right);
        ASSERT_NE(left.node, nullptr);
        ASSERT_NE(right.node, nullptr);
        EXPECT_EQ(left.node->id, left_id);
        EXPECT_EQ(right.node->id, right_id);
        EXPECT_TRUE(left.uses_owned_node_model);
        EXPECT_TRUE(right.uses_owned_node_model);
        EXPECT_EQ(left.model, scene.getNodeById(left_id)->model.get());
        EXPECT_EQ(right.model, scene.getNodeById(right_id)->model.get());
        EXPECT_EQ(left.visible_index, 0);
        EXPECT_EQ(right.visible_index, 1);

        auto state = manager.buildRenderState({.metadata_only = true});
        const auto cropbox_id = scene.getOrCreateCropBoxForSplat(right_id);
        auto* cropbox = scene.getCropBoxData(cropbox_id);
        ASSERT_NE(cropbox, nullptr);
        cropbox->enabled = true;
        state = manager.buildRenderState({.metadata_only = true});
        ASSERT_FALSE(state.cropboxes.empty());

        scopeSceneRenderStateToVisibleSplatNode(
            state,
            scene,
            *right.node,
            right.visible_index,
            scene_coords::nodeVisualizerWorldTransform(scene, right_id));
        EXPECT_EQ(state.combined_model, right.model);
        ASSERT_EQ(state.model_transforms.size(), 1u);
        EXPECT_EQ(
            state.model_transforms.front(),
            scene_coords::nodeVisualizerWorldTransform(scene, right_id));
        EXPECT_EQ(state.transform_indices, nullptr);
        ASSERT_EQ(state.cropboxes.size(), 1u);
        EXPECT_EQ(state.cropboxes.front().parent_node_index, 0);
        EXPECT_FALSE(scene.hasPreparedCombinedModel());
    }

    TEST_F(SceneManagerRenderStateTest, RawPointSourceDeleteUndoKeepsRenderingHint) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto id = scene.addSplat("Raw points", makeTwoPointTestSplat(0.0f, 1.0f));
        scene.getNodeById(id)->point_cloud_source = true;
        const auto uuid = scene.getNodeById(id)->uuid;
        manager.selectNode(id);
        scene.setSelection({0, 1});
        const auto deleted = manager.deleteSelectedGaussiansWithHistory();
        ASSERT_TRUE(deleted) << deleted.error();
        EXPECT_EQ(scene.getNodeByUuid(uuid), nullptr);
        ASSERT_TRUE(op::undoHistory().undo().success);
        const auto* restored = scene.getNodeByUuid(uuid);
        ASSERT_NE(restored, nullptr);
        EXPECT_TRUE(restored->point_cloud_source);
        ASSERT_NE(restored->model, nullptr);
        EXPECT_EQ(restored->model->size(), 2u);
    }

    TEST_F(SceneManagerRenderStateTest, DatasetPointCloudLookupIgnoresUnrelatedCloudOrder) {
        core::Scene scene;
        const auto unrelated = scene.addPointCloud("Imported", makeTestPointCloud());
        EXPECT_EQ(scene.getDatasetPointCloudNode(), nullptr);
        const auto dataset = scene.addDataset("Dataset");
        const auto seed = makeTestPointCloud();
        const auto seed_id = scene.addPointCloud("Seed", seed, dataset);
        ASSERT_NE(scene.getDatasetPointCloudNode(), nullptr);
        EXPECT_EQ(scene.getDatasetPointCloudNode()->id, seed_id);
        scene.setInitialPointCloud(seed);
        ASSERT_TRUE(scene.moveNode(dataset, core::NULL_NODE, 0));
        ASSERT_TRUE(scene.moveNode(unrelated, core::NULL_NODE, 0));
        EXPECT_EQ(scene.getDatasetPointCloudNode()->id, seed_id);
        // Retained seed identity still works if its display parent changes.
        ASSERT_TRUE(scene.reparent(seed_id, core::NULL_NODE));
        EXPECT_EQ(scene.getDatasetPointCloudNode()->id, seed_id);
        scene.removeNodeById(seed_id);
        EXPECT_EQ(scene.getDatasetPointCloudNode(), nullptr);
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonUsesSceneTreeOrder) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        auto mesh = std::make_shared<lfs::core::MeshData>();
        mesh->vertices = lfs::core::Tensor::from_vector(
            std::vector<float>{0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f}, {3, 3}, lfs::core::Device::CPU);
        mesh->indices = lfs::core::Tensor::from_vector(
            std::vector<int32_t>{0, 1, 2}, {1, 3}, lfs::core::Device::CPU);
        const auto mesh_id = scene.addMesh("mesh", mesh);
        scene.setNodeVisibility(scene.addMesh("hidden", mesh), false);
        const auto splat_id = scene.addSplat("splat", makeTestSplat(0.0f));

        const auto nodes = nodeComparisonNodes(scene);
        ASSERT_EQ(nodes.size(), 2u);
        EXPECT_EQ(nodes[0].node->id, mesh_id);
        EXPECT_FALSE(nodes[0].splat_slot.has_value());
        EXPECT_EQ(nodes[1].node->id, splat_id);
        EXPECT_TRUE(nodes[1].splat_slot.has_value());

        const auto left = resolveNodeComparisonDepthSample(scene, 0, SplitViewPanelId::Left);
        ASSERT_NE(left.node, nullptr);
        EXPECT_EQ(left.node->id, mesh_id);
        EXPECT_EQ(left.model, nullptr);
        EXPECT_EQ(left.visible_index, -1);

        ASSERT_TRUE(scene.moveNode(splat_id, core::NULL_NODE, 0));
        const auto reordered = nodeComparisonNodes(scene);
        ASSERT_EQ(reordered.size(), 2u);
        EXPECT_EQ(reordered[0].node->id, splat_id);
        EXPECT_EQ(reordered[1].node->id, mesh_id);
        ASSERT_TRUE(reordered[0].splat_slot.has_value());
        EXPECT_EQ(reordered[0].splat_slot, nodes[1].splat_slot);
        EXPECT_FALSE(reordered[1].splat_slot.has_value());
        const auto moved = resolveNodeComparisonDepthSample(scene, 0, SplitViewPanelId::Left);
        EXPECT_EQ(moved.node->id, splat_id);
        EXPECT_EQ(moved.visible_index, static_cast<int>(*reordered[0].splat_slot));
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonConsolidatedUsesPreparedCombinedWithoutRebuild) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto left_id = scene.addSplat("left", makeTestSplat(0.0f));
        const auto right_id = scene.addSplat("right", makeTestSplat(1.0f));

        ASSERT_EQ(scene.consolidateNodeModels(), 2u);
        ASSERT_TRUE(scene.isConsolidated());
        ASSERT_TRUE(scene.hasPreparedCombinedModel());
        EXPECT_EQ(scene.getNodeById(left_id)->model, nullptr);
        EXPECT_EQ(scene.getNodeById(right_id)->model, nullptr);
        const auto* const prepared = scene.peekCombinedModel();
        ASSERT_NE(prepared, nullptr);
        EXPECT_NE(scene.peekTransformIndices(), nullptr);

        const auto metadata = manager.buildRenderState({.metadata_only = true});
        EXPECT_EQ(metadata.combined_model, nullptr);
        EXPECT_EQ(metadata.transform_indices, nullptr);
        EXPECT_EQ(scene.peekCombinedModel(), prepared);
        EXPECT_FALSE(scene.combinedModelBuildPending());

        const auto left = resolveNodeComparisonDepthSample(scene, 0, SplitViewPanelId::Left);
        EXPECT_FALSE(left.uses_owned_node_model);
        EXPECT_EQ(left.model, prepared);
        EXPECT_EQ(left.node->id, left_id);
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonDispatchesTwoPointCloudsIndependently) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto left_id = scene.addPointCloud("cloud_left", makeTestPointCloud());
        const auto right_id = scene.addPointCloud("cloud_right", makeTestPointCloud());
        scene.setNodeTransform(
            left_id, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 0.0f, 0.0f)));
        scene.setNodeTransform(
            right_id, glm::translate(glm::mat4(1.0f), glm::vec3(-2.0f, 3.0f, 0.0f)));

        const auto nodes = nodeComparisonNodes(scene);
        ASSERT_EQ(nodes.size(), 2u);
        EXPECT_EQ(nodes[0].node->id, left_id);
        EXPECT_EQ(nodes[1].node->id, right_id);

        const auto pair = resolveNodeComparisonPair(scene, 0);
        ASSERT_TRUE(pair.has_value());
        EXPECT_EQ(pair->left.node->id, left_id);
        EXPECT_EQ(pair->right.node->id, right_id);

        Viewport viewport(640, 480);
        RenderSettings settings;
        settings.split_view_mode = SplitViewMode::NodeComparison;
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = nullptr,
            .scene_state = manager.buildRenderState({.metadata_only = true}),
            .settings = settings,
            .render_size = {640, 480},
        };
        for (const auto* const side : {&pair->left, &pair->right}) {
            SCOPED_TRACE(side->node->name);
            EXPECT_FALSE(side->splat_slot.has_value());
            EXPECT_EQ(side->mesh, nullptr);
            ASSERT_NE(side->node->point_cloud, nullptr);
            const std::vector<glm::mat4> transforms{
                scene_coords::nodeVisualizerWorldTransform(scene, side->node->id)};
            const auto request = buildPointCloudNodeRenderRequest(ctx, scene, *side->node, ctx.render_size, transforms);
            ASSERT_NE(request.scene.model_transforms, nullptr);
            EXPECT_EQ(*request.scene.model_transforms, transforms);
        }
        EXPECT_NE(pair->left.node->point_cloud, pair->right.node->point_cloud);
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonDispatchesMixedSplatAndPointCloud) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto splat_id = scene.addSplat("splat_node", makeTestSplat(0.0f));
        const auto cloud_id = scene.addPointCloud("cloud_node", makeTestPointCloud());

        const auto automatic = resolveNodeComparisonPair(scene, 0);
        ASSERT_TRUE(automatic.has_value());
        EXPECT_EQ(automatic->left.node->id, splat_id);
        EXPECT_TRUE(automatic->left.splat_slot.has_value());
        EXPECT_EQ(automatic->right.node->id, cloud_id);
        EXPECT_FALSE(automatic->right.splat_slot.has_value());
        EXPECT_NE(automatic->right.node->point_cloud, nullptr);

        // Pin reversed order: PointCloud on Left, Splat on Right.
        const auto pinned = resolveNodeComparisonPair(scene, 0, cloud_id, splat_id);
        ASSERT_TRUE(pinned.has_value());
        EXPECT_EQ(pinned->left.node->id, cloud_id);
        EXPECT_FALSE(pinned->left.splat_slot.has_value());
        EXPECT_EQ(pinned->right.node->id, splat_id);
        EXPECT_TRUE(pinned->right.splat_slot.has_value());

        const auto left_sample = resolveNodeComparisonDepthSample(
            scene, 0, SplitViewPanelId::Left, cloud_id, splat_id);
        const auto right_sample = resolveNodeComparisonDepthSample(
            scene, 0, SplitViewPanelId::Right, cloud_id, splat_id);
        ASSERT_NE(left_sample.node, nullptr);
        ASSERT_NE(right_sample.node, nullptr);
        EXPECT_EQ(left_sample.node->id, cloud_id);
        EXPECT_EQ(left_sample.model, nullptr);
        EXPECT_EQ(right_sample.node->id, splat_id);
        EXPECT_EQ(right_sample.model, scene.getNodeById(splat_id)->model.get());
    }

    TEST(SplitViewServiceTest, NodeComparisonPairOffsetWalksUniquePairs) {
        EXPECT_FALSE(nodeComparisonPairForOffset(0, 0).has_value());
        EXPECT_FALSE(nodeComparisonPairForOffset(1, 0).has_value());
        ASSERT_TRUE(nodeComparisonPairForOffset(2, 0).has_value());
        EXPECT_EQ(*nodeComparisonPairForOffset(2, 0), (std::pair<size_t, size_t>{0, 1}));
        EXPECT_EQ(*nodeComparisonPairForOffset(3, 0), (std::pair<size_t, size_t>{0, 1}));
        EXPECT_EQ(*nodeComparisonPairForOffset(3, 1), (std::pair<size_t, size_t>{0, 2}));
        EXPECT_EQ(*nodeComparisonPairForOffset(3, 2), (std::pair<size_t, size_t>{1, 2}));
        EXPECT_EQ(*nodeComparisonPairForOffset(3, 3), (std::pair<size_t, size_t>{0, 1}));
    }

    TEST_F(SceneManagerRenderStateTest, TrainingRoiDoesNotCreateViewportCropFilters) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model = scene.addSplat("Training model", makeTestSplat(0.0f));
        const auto other = scene.addSplat("Other model", makeTestSplat(2.0f));
        ASSERT_NE(model, core::NULL_NODE);
        ASSERT_NE(other, core::NULL_NODE);
        scene.setTrainingModelNode(model);
        const auto roi_box = scene.addCropBox("Training ROI box", model);
        const auto other_box = scene.addCropBox("Other crop", other);
        ASSERT_NE(roi_box, core::NULL_NODE);
        ASSERT_NE(other_box, core::NULL_NODE);
        scene.getCropBoxData(roi_box)->enabled = true;
        scene.getCropBoxData(other_box)->enabled = true;
        core::CropPolygonData polygon;
        polygon.vertices = {{-1.f, -1.f}, {1.f, -1.f}, {0.f, 1.f}};
        polygon.half_depth = 1.f;
        polygon.enabled = true;
        const auto roi_polygon = scene.addCropPolygon("Training ROI polygon", model, polygon);
        ASSERT_NE(roi_polygon, core::NULL_NODE);
        Viewport viewport(640, 480);
        const auto state = manager.buildRenderState();
        FrameContext ctx{.viewport = viewport, .scene_manager = &manager, .scene_state = state, .settings = RenderSettings{}, .render_size = {640, 480}, .training_active = true};
        const auto request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_EQ(request.filters.crop_regions.size(), 1u);
        EXPECT_EQ(request.filters.crop_regions.front().parent_node_index, scene.getVisibleNodeIndex(other));
        EXPECT_TRUE(request.filters.crop_polygon_regions.empty());
        EXPECT_TRUE(scene.getCropBoxData(roi_box)->enabled);
        EXPECT_TRUE(scene.getCropPolygonData(roi_polygon)->enabled);
        ctx.training_active = false;
        const auto completed = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_EQ(completed.filters.crop_regions.size(), 1u);
        EXPECT_TRUE(completed.filters.crop_polygon_regions.empty());
        scene.setTrainingModelNode(core::NULL_NODE);
        const auto editing = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_EQ(editing.filters.crop_regions.size(), 2u);
        EXPECT_EQ(editing.filters.crop_polygon_regions.size(), 1u);
    }

    TEST_F(SceneManagerRenderStateTest, HiddenEnabledCropBoxStillFiltersRender) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model_id = scene.addSplat("Model", makeTestSplat(0.0f));
        const auto cropbox_id = scene.getOrCreateCropBoxForSplat(model_id);
        ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);

        auto* cropbox = scene.getCropBoxData(cropbox_id);
        ASSERT_NE(cropbox, nullptr);
        cropbox->min = {-0.25f, -0.25f, -0.25f};
        cropbox->max = {0.25f, 0.25f, 0.25f};
        cropbox->enabled = true;
        scene.setNodeVisibility(cropbox_id, false);

        Viewport viewport(640, 480);
        RenderSettings settings;
        const auto scene_state = manager.buildRenderState();
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
        };

        const auto request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_TRUE(request.filters.crop_region.has_value());
        EXPECT_EQ(request.filters.crop_region->bounds.min, cropbox->min);
        EXPECT_EQ(request.filters.crop_region->bounds.max, cropbox->max);
    }

    TEST_F(SceneManagerRenderStateTest, CropBoxWireframeSelectionHonorsParentSelectionAndVisibility) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model_a_id = scene.addSplat("ModelA", makeTestSplat(0.0f));
        const auto model_b_id = scene.addSplat("ModelB", makeTestSplat(2.0f));
        ASSERT_NE(model_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(model_b_id, lfs::core::NULL_NODE);

        const auto cropbox_id = scene.getOrCreateCropBoxForSplat(model_a_id);
        ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);
        auto* cropbox = scene.getCropBoxData(cropbox_id);
        ASSERT_NE(cropbox, nullptr);
        cropbox->enabled = true;

        manager.selectNode("ModelB");
        auto state = manager.buildRenderState();
        EXPECT_EQ(manager.getSelectedNodeCropBoxId(), lfs::core::NULL_NODE);
        EXPECT_EQ(manager.getActiveSelectionCropBoxId(), lfs::core::NULL_NODE);
        EXPECT_EQ(state.selected_cropbox_index, -1);
        ASSERT_EQ(state.cropboxes.size(), 1u);
        EXPECT_TRUE(state.cropboxes.front().effectively_visible);

        Viewport viewport(640, 480);
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = state,
            .settings = RenderSettings{},
            .render_size = {640, 480},
        };
        auto request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_TRUE(request.filters.crop_region.has_value());
        ASSERT_EQ(request.filters.crop_regions.size(), 1u);
        EXPECT_EQ(request.filters.crop_regions.front().parent_node_index, scene.getVisibleNodeIndex(model_a_id));

        manager.selectNode("ModelA");
        state = manager.buildRenderState();
        EXPECT_EQ(manager.getSelectedNodeCropBoxId(), cropbox_id);
        EXPECT_EQ(manager.getActiveSelectionCropBoxId(), cropbox_id);
        ASSERT_GE(state.selected_cropbox_index, 0);
        ASSERT_LT(static_cast<size_t>(state.selected_cropbox_index), state.cropboxes.size());
        EXPECT_EQ(state.cropboxes[static_cast<size_t>(state.selected_cropbox_index)].node_id, cropbox_id);
        EXPECT_TRUE(state.cropboxes[static_cast<size_t>(state.selected_cropbox_index)].effectively_visible);

        scene.setNodeVisibility(cropbox_id, false);
        state = manager.buildRenderState();
        EXPECT_EQ(manager.getSelectedNodeCropBoxId(), cropbox_id);
        EXPECT_EQ(manager.getActiveSelectionCropBoxId(), cropbox_id);
        ASSERT_EQ(state.cropboxes.size(), 1u);
        EXPECT_EQ(state.cropboxes.front().node_id, cropbox_id);
        EXPECT_FALSE(state.cropboxes.front().effectively_visible);

        ctx.scene_state = state;
        request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_TRUE(request.filters.crop_region.has_value());
    }

    TEST_F(SceneManagerRenderStateTest, EnabledCropBoxesRemainScopedToTheirParents) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model_a_id = scene.addSplat("ModelA", makeTestSplat(0.0f));
        const auto model_b_id = scene.addSplat("ModelB", makeTestSplat(2.0f));
        ASSERT_NE(model_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(model_b_id, lfs::core::NULL_NODE);

        const auto cropbox_a_id = scene.getOrCreateCropBoxForSplat(model_a_id);
        ASSERT_NE(cropbox_a_id, lfs::core::NULL_NODE);
        auto* cropbox_a = scene.getCropBoxData(cropbox_a_id);
        ASSERT_NE(cropbox_a, nullptr);
        cropbox_a->min = {-2.0f, -2.0f, -2.0f};
        cropbox_a->max = {-1.0f, -1.0f, -1.0f};
        cropbox_a->enabled = true;

        Viewport viewport(640, 480);
        RenderSettings settings;
        settings.desaturate_cropping = true;

        manager.selectNode("ModelB");
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = manager.buildRenderState(),
            .settings = settings,
            .render_size = {640, 480},
        };
        auto request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_TRUE(request.filters.crop_region.has_value());
        ASSERT_EQ(request.filters.crop_regions.size(), 1u);
        EXPECT_EQ(request.filters.crop_regions.front().bounds.min, cropbox_a->min);
        EXPECT_EQ(request.filters.crop_regions.front().bounds.max, cropbox_a->max);
        EXPECT_EQ(request.filters.crop_regions.front().parent_node_index, scene.getVisibleNodeIndex(model_a_id));

        const auto cropbox_b_id = scene.getOrCreateCropBoxForSplat(model_b_id);
        ASSERT_NE(cropbox_b_id, lfs::core::NULL_NODE);
        auto* cropbox_b = scene.getCropBoxData(cropbox_b_id);
        ASSERT_NE(cropbox_b, nullptr);
        cropbox_b->min = {1.0f, 1.0f, 1.0f};
        cropbox_b->max = {2.0f, 2.0f, 2.0f};
        cropbox_b->enabled = true;

        ctx.scene_state = manager.buildRenderState();
        request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_TRUE(request.filters.crop_region.has_value());
        ASSERT_EQ(request.filters.crop_regions.size(), 2u);
        const auto* filter_a = request.filters.crop_regions[0].parent_node_index == scene.getVisibleNodeIndex(model_a_id)
                                   ? &request.filters.crop_regions[0]
                                   : &request.filters.crop_regions[1];
        const auto* filter_b = request.filters.crop_regions[0].parent_node_index == scene.getVisibleNodeIndex(model_b_id)
                                   ? &request.filters.crop_regions[0]
                                   : &request.filters.crop_regions[1];
        EXPECT_EQ(filter_a->bounds.min, cropbox_a->min);
        EXPECT_EQ(filter_a->bounds.max, cropbox_a->max);
        EXPECT_EQ(filter_b->bounds.min, cropbox_b->min);
        EXPECT_EQ(filter_b->bounds.max, cropbox_b->max);
        EXPECT_TRUE(filter_a->desaturate);
        EXPECT_TRUE(filter_b->desaturate);

        ctx.settings.desaturate_cropping = false;
        request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_EQ(request.filters.crop_regions.size(), 2u);
        EXPECT_FALSE(request.filters.crop_regions[0].desaturate);
        EXPECT_FALSE(request.filters.crop_regions[1].desaturate);

        scene.setNodeVisibility(model_a_id, false);
        ctx.scene_state = manager.buildRenderState();
        request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_TRUE(request.filters.crop_region.has_value());
        ASSERT_EQ(request.filters.crop_regions.size(), 1u);
        EXPECT_EQ(request.filters.crop_regions.front().parent_node_index, scene.getVisibleNodeIndex(model_b_id));
        EXPECT_EQ(request.filters.crop_regions.front().bounds.min, cropbox_b->min);
        EXPECT_EQ(request.filters.crop_regions.front().bounds.max, cropbox_b->max);
    }

    TEST_F(SceneManagerRenderStateTest, MultipleEnabledCropBoxesWithoutSelectionRemainParentScoped) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model_a_id = scene.addSplat("ModelA", makeTestSplat(0.0f));
        const auto model_b_id = scene.addSplat("ModelB", makeTestSplat(2.0f));
        ASSERT_NE(model_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(model_b_id, lfs::core::NULL_NODE);

        const auto cropbox_a_id = scene.getOrCreateCropBoxForSplat(model_a_id);
        const auto cropbox_b_id = scene.getOrCreateCropBoxForSplat(model_b_id);
        ASSERT_NE(cropbox_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(cropbox_b_id, lfs::core::NULL_NODE);
        ASSERT_NE(scene.getCropBoxData(cropbox_a_id), nullptr);
        ASSERT_NE(scene.getCropBoxData(cropbox_b_id), nullptr);
        scene.getCropBoxData(cropbox_a_id)->enabled = true;
        scene.getCropBoxData(cropbox_b_id)->enabled = true;
        manager.clearSelection();

        Viewport viewport(640, 480);
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = manager.buildRenderState(),
            .settings = RenderSettings{},
            .render_size = {640, 480},
        };

        const auto request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_TRUE(request.filters.crop_region.has_value());
        ASSERT_EQ(request.filters.crop_regions.size(), 2u);
        EXPECT_NE(request.filters.crop_regions[0].parent_node_index, request.filters.crop_regions[1].parent_node_index);
        EXPECT_FALSE(request.filters.crop_regions[0].desaturate);
        EXPECT_FALSE(request.filters.crop_regions[1].desaturate);
    }

    TEST_F(SceneManagerRenderStateTest, LiveCropboxPreviewOverridesOnlyEditedParent) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model_a_id = scene.addSplat("ModelA", makeTestSplat(0.0f));
        const auto model_b_id = scene.addSplat("ModelB", makeTestSplat(2.0f));
        ASSERT_NE(model_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(model_b_id, lfs::core::NULL_NODE);

        const auto cropbox_a_id = scene.getOrCreateCropBoxForSplat(model_a_id);
        const auto cropbox_b_id = scene.getOrCreateCropBoxForSplat(model_b_id);
        ASSERT_NE(cropbox_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(cropbox_b_id, lfs::core::NULL_NODE);
        auto* cropbox_a = scene.getCropBoxData(cropbox_a_id);
        auto* cropbox_b = scene.getCropBoxData(cropbox_b_id);
        ASSERT_NE(cropbox_a, nullptr);
        ASSERT_NE(cropbox_b, nullptr);
        cropbox_a->min = {-2.0f, -2.0f, -2.0f};
        cropbox_a->max = {-1.0f, -1.0f, -1.0f};
        cropbox_a->enabled = true;
        cropbox_b->min = {1.0f, 1.0f, 1.0f};
        cropbox_b->max = {2.0f, 2.0f, 2.0f};
        cropbox_b->enabled = true;

        Viewport viewport(640, 480);
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = manager.buildRenderState(),
            .settings = RenderSettings{},
            .render_size = {640, 480},
            .gizmo = {
                .cropbox_active = true,
                .cropbox_min = {-0.5f, -0.5f, -0.5f},
                .cropbox_max = {0.5f, 0.5f, 0.5f},
                .cropbox_transform = glm::mat4(1.0f),
                .cropbox_affects_render = true,
                .cropbox_parent_node_index = scene.getVisibleNodeIndex(model_a_id),
            },
        };

        const auto request = buildViewportRenderRequest(ctx, {640, 480});
        ASSERT_EQ(request.filters.crop_regions.size(), 2u);
        const auto* filter_a = request.filters.crop_regions[0].parent_node_index == scene.getVisibleNodeIndex(model_a_id)
                                   ? &request.filters.crop_regions[0]
                                   : &request.filters.crop_regions[1];
        const auto* filter_b = request.filters.crop_regions[0].parent_node_index == scene.getVisibleNodeIndex(model_b_id)
                                   ? &request.filters.crop_regions[0]
                                   : &request.filters.crop_regions[1];
        EXPECT_EQ(filter_a->bounds.min, glm::vec3(-0.5f));
        EXPECT_EQ(filter_a->bounds.max, glm::vec3(0.5f));
        EXPECT_EQ(filter_b->bounds.min, cropbox_b->min);
        EXPECT_EQ(filter_b->bounds.max, cropbox_b->max);
    }
    TEST_F(SceneManagerRenderStateTest, ApplyCropBoxTargetsOnlyParentSplat) {
        SceneManager manager;
        services().set(&manager);
        auto& scene = manager.getScene();
        const auto model_a_id = scene.addSplat("ModelA", makeTwoPointTestSplat(0.0f, 2.0f));
        const auto model_b_id = scene.addSplat("ModelB", makeTwoPointTestSplat(0.0f, 2.0f));
        ASSERT_NE(model_a_id, lfs::core::NULL_NODE);
        ASSERT_NE(model_b_id, lfs::core::NULL_NODE);
        auto* model_a = scene.getMutableNode("ModelA");
        auto* model_b = scene.getMutableNode("ModelB");
        ASSERT_NE(model_a, nullptr);
        ASSERT_NE(model_b, nullptr);
        ASSERT_TRUE(model_a->model);
        ASSERT_TRUE(model_b->model);
        ASSERT_EQ(model_a->model->visible_count(), 2u);
        ASSERT_EQ(model_b->model->visible_count(), 2u);
        ASSERT_FALSE(model_a->model->has_deleted_mask());
        ASSERT_FALSE(model_b->model->has_deleted_mask());

        lfs::geometry::BoundingBox crop_box;
        crop_box.setBounds(glm::vec3(-0.5f, -0.5f, -0.5f), glm::vec3(0.5f, 0.5f, 3.0f));
        lfs::core::events::cmd::CropPLY{
            .crop_box = crop_box,
            .inverse = false,
            .target_node_id = static_cast<int32_t>(model_a_id),
        }
            .emit();

        model_a = scene.getMutableNode("ModelA");
        model_b = scene.getMutableNode("ModelB");
        ASSERT_NE(model_a, nullptr);
        ASSERT_NE(model_b, nullptr);
        ASSERT_TRUE(model_a->model);
        ASSERT_TRUE(model_b->model);
        EXPECT_TRUE(model_a->model->has_deleted_mask());
        EXPECT_FALSE(model_b->model->has_deleted_mask());
        EXPECT_EQ(model_b->model->visible_count(), 2u);
    }

    TEST_F(SceneManagerRenderStateTest, NewEllipsoidRepairsOnlyNonpositiveRadii) {
        for (const std::string shape : {"single", "flat", "volume", "tiny"}) {
            SCOPED_TRACE(shape);
            SceneManager manager;
            services().set(&manager);
            auto& scene = manager.getScene();
            auto model = shape == "single" ? makeTestSplat(1.0f) : makeTwoPointTestSplat(0.0f, 2.0f);
            if (shape == "volume" || shape == "tiny") {
                const float scale = shape == "tiny" ? 1e-6f : 1.0f;
                model->means_raw() = core::Tensor::from_vector(
                    {0.0f, 0.0f, 0.0f, 2.0f * scale, 4.0f * scale, 6.0f * scale},
                    {size_t{2}, size_t{3}}, core::Device::CPU);
            }
            const auto parent = scene.addSplat("model", std::move(model));
            glm::vec3 min_bounds, max_bounds;
            ASSERT_TRUE(scene.getNodeBounds(parent, min_bounds, max_bounds));
            auto expected = (max_bounds - min_bounds) * 0.5f * 1.732050808f;
            for (int axis = 0; axis < 3; ++axis) {
                if (expected[axis] <= 0.0f)
                    expected[axis] = 1e-4f;
            }
            const auto result = cap::ensureEllipsoid(manager, nullptr, parent);
            ASSERT_TRUE(result) << result.error();
            const auto* node = scene.getNodeById(*result);
            ASSERT_NE(node, nullptr);
            EXPECT_EQ(node->ellipsoid->radii, expected);
            EXPECT_EQ(glm::vec3(scene.getNodeTransform(node->name)[3]), (min_bounds + max_bounds) * 0.5f);
            ASSERT_TRUE(op::undoHistory().undo().success);
            EXPECT_EQ(scene.getEllipsoidForSplat(parent), core::NULL_NODE);
            ASSERT_TRUE(op::undoHistory().redo().success);
            node = scene.getNode("model_ellipsoid");
            ASSERT_NE(node, nullptr);
            EXPECT_EQ(node->ellipsoid->radii, expected);

            core::EllipsoidData legacy = *node->ellipsoid;
            legacy.radii = glm::vec3(1e-6f, 2e-6f, 3e-6f);
            scene.setEllipsoidData(node->id, legacy);
            const auto existing = cap::ensureEllipsoid(manager, nullptr, parent);
            ASSERT_TRUE(existing);
            EXPECT_EQ(scene.getNodeById(*existing)->ellipsoid->radii, legacy.radii);
            op::undoHistory().clear();
            services().clear();
        }
    }

    TEST_F(SceneManagerRenderStateTest, EnsureEllipsoidConvertsExistingCropBoxInPlace) {
        SceneManager manager;
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        const auto cropbox_id = scene.addCropBox("Model_cropbox", parent_id);
        ASSERT_NE(cropbox_id, lfs::core::NULL_NODE);
        auto* cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_NE(cropbox_node->cropbox, nullptr);
        cropbox_node->cropbox->min = {-3.0f, -5.0f, -7.0f};
        cropbox_node->cropbox->max = {3.0f, 5.0f, 7.0f};
        cropbox_node->cropbox->enabled = true;
        cropbox_node->cropbox->inverse = true;
        cropbox_node->cropbox->color = {0.25f, 0.5f, 0.75f};
        cropbox_node->cropbox->line_width = 5.0f;
        cropbox_node->cropbox->flash_intensity = 0.4f;
        const glm::mat4 transform =
            glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)),
                        glm::radians(30.0f),
                        glm::vec3(0.0f, 1.0f, 0.0f));
        scene.setNodeTransform(cropbox_node->name, transform);
        scene.setNodeVisibility(cropbox_id, false);
        manager.selectNode(cropbox_node->name);

        auto result = cap::ensureEllipsoid(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(result) << result.error();
        EXPECT_EQ(*result, cropbox_id);
        EXPECT_EQ(scene.getCropBoxForSplat(parent_id), lfs::core::NULL_NODE);
        EXPECT_EQ(scene.getEllipsoidForSplat(parent_id), cropbox_id);

        const auto* converted = scene.getNodeById(cropbox_id);
        ASSERT_NE(converted, nullptr);
        EXPECT_EQ(converted->type, lfs::core::NodeType::ELLIPSOID);
        EXPECT_EQ(converted->name, "Model_cropbox");
        EXPECT_FALSE(converted->cropbox);
        ASSERT_TRUE(converted->ellipsoid);
        EXPECT_EQ(converted->parent_id, parent_id);
        EXPECT_FALSE(converted->visible.get());
        EXPECT_TRUE(converted->ellipsoid->enabled);
        EXPECT_TRUE(converted->ellipsoid->inverse);
        EXPECT_EQ(converted->ellipsoid->color, glm::vec3(0.25f, 0.5f, 0.75f));
        EXPECT_FLOAT_EQ(converted->ellipsoid->line_width, 5.0f);
        EXPECT_FLOAT_EQ(converted->ellipsoid->flash_intensity, 0.4f);
        EXPECT_EQ(converted->ellipsoid->radii, glm::vec3(3.0f, 5.0f, 7.0f));
        EXPECT_EQ(scene.getNodeTransform(converted->name), transform);
        EXPECT_EQ(manager.getSelectedNodeName(), converted->name);

        const auto settings = rendering_manager.getSettings();
        EXPECT_FALSE(settings.show_crop_box);
        EXPECT_FALSE(settings.use_crop_box);
        EXPECT_FALSE(settings.show_ellipsoid);
        EXPECT_TRUE(settings.use_ellipsoid);

        const auto state = manager.buildRenderState();
        EXPECT_TRUE(state.cropboxes.empty());
        ASSERT_EQ(state.ellipsoids.size(), 1u);
        EXPECT_EQ(state.ellipsoids.front().node_id, cropbox_id);
    }

    TEST_F(SceneManagerRenderStateTest, DefaultCropBoxConvertsToEllipsoidAtCropCenter) {
        SceneManager manager;
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        const auto cropbox_id = *cropbox_result;
        const auto* cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_TRUE(cropbox_node->cropbox);
        EXPECT_EQ(cropbox_node->cropbox->min, glm::vec3(-0.5f, -1e-4f, -1e-4f));
        EXPECT_EQ(cropbox_node->cropbox->max, glm::vec3(0.5f, 1e-4f, 1e-4f));
        const glm::mat4 cropbox_transform = scene.getNodeTransform(cropbox_node->name);
        EXPECT_EQ(glm::vec3(cropbox_transform[3]), glm::vec3(0.5f, 0.0f, 0.0f));

        auto ellipsoid_result = cap::ensureEllipsoid(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(ellipsoid_result) << ellipsoid_result.error();
        EXPECT_EQ(*ellipsoid_result, cropbox_id);

        const auto* ellipsoid_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(ellipsoid_node, nullptr);
        EXPECT_EQ(ellipsoid_node->type, lfs::core::NodeType::ELLIPSOID);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        EXPECT_EQ(ellipsoid_node->ellipsoid->radii, glm::vec3(0.5f, 1e-4f, 1e-4f));
        EXPECT_EQ(scene.getNodeTransform(ellipsoid_node->name), cropbox_transform);
    }

    TEST_F(SceneManagerRenderStateTest, AddCropCommandsConvertSelectedCropVolumeViaParent) {
        SceneManager manager;
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        services().set(&rendering_manager);
        EditorContext editor;
        services().set(&editor);
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        const auto cropbox_id = *cropbox_result;
        const auto* cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_TRUE(cropbox_node->cropbox);

        lfs::core::events::cmd::AddCropEllipsoid{.node_name = cropbox_node->name}.emit();

        const auto* ellipsoid_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(ellipsoid_node, nullptr);
        EXPECT_EQ(ellipsoid_node->type, lfs::core::NodeType::ELLIPSOID);
        EXPECT_EQ(scene.getEllipsoidForSplat(parent_id), cropbox_id);
        EXPECT_EQ(scene.getCropBoxForSplat(parent_id), lfs::core::NULL_NODE);
        EXPECT_EQ(manager.getSelectedNodeName(), ellipsoid_node->name);
        EXPECT_EQ(editor.getActiveOperator(), "builtin.cropbox");

        lfs::core::events::cmd::AddCropBox{.node_name = ellipsoid_node->name}.emit();

        const auto* converted_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(converted_node, nullptr);
        EXPECT_EQ(converted_node->type, lfs::core::NodeType::CROPBOX);
        EXPECT_EQ(scene.getCropBoxForSplat(parent_id), cropbox_id);
        EXPECT_EQ(scene.getEllipsoidForSplat(parent_id), lfs::core::NULL_NODE);
        EXPECT_EQ(manager.getSelectedNodeName(), converted_node->name);
        EXPECT_EQ(editor.getActiveOperator(), "builtin.cropbox");
    }

    TEST_F(SceneManagerRenderStateTest, AddCropCommandsRevealExistingHiddenCropVolume) {
        SceneManager manager;
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        services().set(&rendering_manager);
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        const auto cropbox_id = *cropbox_result;
        const auto* cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);

        manager.setNodeVisibility(cropbox_id, false);
        lfs::core::events::cmd::AddCropBox{.node_name = "Model"}.emit();

        cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        EXPECT_TRUE(cropbox_node->visible);
        EXPECT_EQ(cropbox_node->type, lfs::core::NodeType::CROPBOX);
        EXPECT_EQ(manager.getSelectedNodeName(), cropbox_node->name);

        manager.setNodeVisibility(cropbox_id, false);
        lfs::core::events::cmd::AddCropEllipsoid{.node_name = cropbox_node->name}.emit();

        const auto* ellipsoid_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(ellipsoid_node, nullptr);
        EXPECT_TRUE(ellipsoid_node->visible);
        EXPECT_EQ(ellipsoid_node->type, lfs::core::NodeType::ELLIPSOID);
        EXPECT_EQ(scene.getEllipsoidForSplat(parent_id), cropbox_id);
        EXPECT_EQ(manager.getSelectedNodeName(), ellipsoid_node->name);
    }

    TEST_F(SceneManagerRenderStateTest, ResetAndFitPreserveEnabledCropEffects) {
        SceneManager manager;
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        services().set(&rendering_manager);
        auto& scene = manager.getScene();
        const auto parent_id = scene.addSplat("Model", makeTestSplat(0.0f));
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        const auto cropbox_id = *cropbox_result;
        auto* cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_TRUE(cropbox_node->cropbox);
        cropbox_node->cropbox->enabled = true;
        manager.selectNode(cropbox_node->name);

        auto settings = rendering_manager.getSettings();
        settings.use_crop_box = false;
        rendering_manager.updateSettings(settings);
        lfs::core::events::cmd::ResetCropBox{}.emit();

        cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_TRUE(cropbox_node->cropbox);
        EXPECT_TRUE(cropbox_node->cropbox->enabled);
        EXPECT_TRUE(rendering_manager.getSettings().use_crop_box);

        Viewport viewport(640, 480);
        auto scene_state = manager.buildRenderState();
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = scene_state,
            .settings = rendering_manager.getSettings(),
            .render_size = {640, 480},
        };
        auto request = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_TRUE(request.filters.crop_region.has_value());

        settings = rendering_manager.getSettings();
        settings.use_crop_box = false;
        rendering_manager.updateSettings(settings);
        lfs::core::events::cmd::FitCropBoxToScene{.use_percentile = false}.emit();
        cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_TRUE(cropbox_node->cropbox);
        EXPECT_TRUE(cropbox_node->cropbox->enabled);
        EXPECT_TRUE(rendering_manager.getSettings().use_crop_box);
        scene_state = manager.buildRenderState();
        ctx.scene_state = scene_state;
        ctx.settings = rendering_manager.getSettings();
        request = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_TRUE(request.filters.crop_region.has_value());

        lfs::core::events::cmd::AddCropEllipsoid{.node_name = cropbox_node->name}.emit();
        auto* ellipsoid_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        ellipsoid_node->ellipsoid->enabled = true;
        settings = rendering_manager.getSettings();
        settings.use_ellipsoid = false;
        rendering_manager.updateSettings(settings);
        lfs::core::events::cmd::ResetEllipsoid{}.emit();

        ellipsoid_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        EXPECT_TRUE(ellipsoid_node->ellipsoid->enabled);
        EXPECT_TRUE(rendering_manager.getSettings().use_ellipsoid);
        scene_state = manager.buildRenderState();
        ctx.scene_state = scene_state;
        ctx.settings = rendering_manager.getSettings();
        request = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_TRUE(request.filters.ellipsoid_region.has_value());

        settings = rendering_manager.getSettings();
        settings.use_ellipsoid = false;
        rendering_manager.updateSettings(settings);
        lfs::core::events::cmd::FitEllipsoidToScene{.use_percentile = false}.emit();
        ellipsoid_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        EXPECT_TRUE(ellipsoid_node->ellipsoid->enabled);
        EXPECT_TRUE(rendering_manager.getSettings().use_ellipsoid);
        scene_state = manager.buildRenderState();
        ctx.scene_state = scene_state;
        ctx.settings = rendering_manager.getSettings();
        request = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_TRUE(request.filters.ellipsoid_region.has_value());
    }

    TEST_F(SceneManagerRenderStateTest, DeletingSelectedCropVolumeSelectsParentAndClearsRenderState) {
        SceneManager manager;
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        services().set(&manager);
        services().set(&rendering_manager);
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        const auto cropbox_id = *cropbox_result;
        const auto* cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        manager.selectNode(cropbox_node->name);

        auto settings = rendering_manager.getSettings();
        settings.show_crop_box = true;
        settings.use_crop_box = true;
        rendering_manager.updateSettings(settings);

        manager.removePLY(cropbox_node->name);

        EXPECT_EQ(scene.getCropBoxForSplat(parent_id), lfs::core::NULL_NODE);
        EXPECT_EQ(manager.getSelectedNodeName(), "Model");
        settings = rendering_manager.getSettings();
        EXPECT_FALSE(settings.show_crop_box);
        EXPECT_FALSE(settings.use_crop_box);
        EXPECT_TRUE(manager.buildRenderState().cropboxes.empty());
    }

    TEST_F(SceneManagerRenderStateTest, EnsureCropBoxConvertsExistingEllipsoidAndUndoRedoRestoresShape) {
        SceneManager manager;
        lfs::vis::screen::ScreenService rendering_manager_views;
        RenderingManager rendering_manager{rendering_manager_views};
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        const auto ellipsoid_id = scene.addEllipsoid("Model_ellipsoid", parent_id);
        ASSERT_NE(ellipsoid_id, lfs::core::NULL_NODE);
        auto* ellipsoid_node = scene.getNodeById(ellipsoid_id);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_NE(ellipsoid_node->ellipsoid, nullptr);
        ellipsoid_node->ellipsoid->radii = {2.0f, 3.0f, 4.0f};
        ellipsoid_node->ellipsoid->enabled = true;
        ellipsoid_node->ellipsoid->inverse = true;
        ellipsoid_node->ellipsoid->color = {0.8f, 0.6f, 0.4f};
        ellipsoid_node->ellipsoid->line_width = 6.0f;
        ellipsoid_node->ellipsoid->flash_intensity = 0.3f;
        const glm::mat4 transform = glm::scale(
            glm::translate(glm::mat4(1.0f), glm::vec3(-1.0f, 2.0f, -3.0f)),
            glm::vec3(1.0f, 2.0f, 3.0f));
        scene.setNodeTransform(ellipsoid_node->name, transform);
        scene.setNodeVisibility(ellipsoid_id, false);
        manager.selectNode(ellipsoid_node->name);

        auto result = cap::ensureCropBox(manager, &rendering_manager, parent_id);
        ASSERT_TRUE(result) << result.error();
        EXPECT_EQ(*result, ellipsoid_id);
        EXPECT_EQ(scene.getCropBoxForSplat(parent_id), ellipsoid_id);
        EXPECT_EQ(scene.getEllipsoidForSplat(parent_id), lfs::core::NULL_NODE);

        auto* converted = scene.getNodeById(ellipsoid_id);
        ASSERT_NE(converted, nullptr);
        EXPECT_EQ(converted->type, lfs::core::NodeType::CROPBOX);
        EXPECT_EQ(converted->name, "Model_ellipsoid");
        ASSERT_TRUE(converted->cropbox);
        EXPECT_FALSE(converted->ellipsoid);
        EXPECT_EQ(converted->cropbox->min, glm::vec3(-2.0f, -3.0f, -4.0f));
        EXPECT_EQ(converted->cropbox->max, glm::vec3(2.0f, 3.0f, 4.0f));
        EXPECT_TRUE(converted->cropbox->enabled);
        EXPECT_TRUE(converted->cropbox->inverse);
        EXPECT_EQ(converted->cropbox->color, glm::vec3(0.8f, 0.6f, 0.4f));
        EXPECT_FLOAT_EQ(converted->cropbox->line_width, 6.0f);
        EXPECT_FLOAT_EQ(converted->cropbox->flash_intensity, 0.3f);
        EXPECT_EQ(scene.getNodeTransform(converted->name), transform);
        EXPECT_EQ(manager.getSelectedNodeName(), converted->name);

        auto settings = rendering_manager.getSettings();
        EXPECT_FALSE(settings.show_ellipsoid);
        EXPECT_FALSE(settings.use_ellipsoid);
        EXPECT_FALSE(settings.show_crop_box);
        EXPECT_TRUE(settings.use_crop_box);

        auto state = manager.buildRenderState();
        ASSERT_EQ(state.cropboxes.size(), 1u);
        EXPECT_TRUE(state.ellipsoids.empty());

        auto undo_result = op::undoHistory().undo();
        ASSERT_TRUE(undo_result.success);
        const auto* undone = scene.getNode("Model_ellipsoid");
        ASSERT_NE(undone, nullptr);
        EXPECT_EQ(undone->type, lfs::core::NodeType::ELLIPSOID);
        ASSERT_TRUE(undone->ellipsoid);
        EXPECT_FALSE(undone->cropbox);
        EXPECT_EQ(undone->ellipsoid->radii, glm::vec3(2.0f, 3.0f, 4.0f));
        EXPECT_TRUE(undone->ellipsoid->enabled);
        EXPECT_TRUE(undone->ellipsoid->inverse);
        EXPECT_FALSE(undone->visible.get());
        EXPECT_EQ(manager.getSelectedNodeName(), "Model_ellipsoid");

        auto redo_result = op::undoHistory().redo();
        ASSERT_TRUE(redo_result.success);
        const auto* redone = scene.getNode("Model_ellipsoid");
        ASSERT_NE(redone, nullptr);
        EXPECT_EQ(redone->type, lfs::core::NodeType::CROPBOX);
        ASSERT_TRUE(redone->cropbox);
        EXPECT_FALSE(redone->ellipsoid);
        EXPECT_EQ(redone->cropbox->min, glm::vec3(-2.0f, -3.0f, -4.0f));
        EXPECT_EQ(redone->cropbox->max, glm::vec3(2.0f, 3.0f, 4.0f));
        EXPECT_TRUE(redone->cropbox->enabled);
        EXPECT_TRUE(redone->cropbox->inverse);
    }

    TEST_F(SceneManagerRenderStateTest, PointCloudRequestUsesSelectedEnabledEllipsoidCrop) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto ellipsoid_result = cap::ensureEllipsoid(manager, nullptr, parent_id);
        ASSERT_TRUE(ellipsoid_result) << ellipsoid_result.error();
        auto* ellipsoid_node = scene.getNodeById(*ellipsoid_result);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        ellipsoid_node->ellipsoid->enabled = true;
        ellipsoid_node->ellipsoid->inverse = true;
        ellipsoid_node->ellipsoid->radii = {2.0f, 3.0f, 4.0f};
        const auto transform = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f));
        scene.setNodeTransform(ellipsoid_node->name, transform);
        manager.selectNode(ellipsoid_node->name);

        Viewport viewport(640, 480);
        auto scene_state = manager.buildRenderState();
        ASSERT_EQ(scene_state.ellipsoids.size(), 1u);
        RenderSettings settings;
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
        };
        const std::vector<glm::mat4> transforms = scene_state.model_transforms;

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        ASSERT_TRUE(request.filters.crop_ellipsoid.has_value());
        EXPECT_FALSE(request.filters.crop_box.has_value());
        EXPECT_EQ(request.filters.crop_ellipsoid->radii, glm::vec3(2.0f, 3.0f, 4.0f));
        EXPECT_EQ(request.filters.crop_ellipsoid->transform,
                  glm::inverse(scene_state.ellipsoids.front().world_transform));
        EXPECT_TRUE(request.filters.crop_inverse);
        EXPECT_FALSE(request.filters.crop_desaturate);
    }

    TEST_F(SceneManagerRenderStateTest, PointCloudRequestIgnoresDisabledSelectedEllipsoidCrop) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto ellipsoid_result = cap::ensureEllipsoid(manager, nullptr, parent_id);
        ASSERT_TRUE(ellipsoid_result) << ellipsoid_result.error();
        auto* ellipsoid_node = scene.getNodeById(*ellipsoid_result);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        ellipsoid_node->ellipsoid->enabled = false;
        manager.selectNode(ellipsoid_node->name);

        Viewport viewport(640, 480);
        auto scene_state = manager.buildRenderState();
        RenderSettings settings;
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
        };
        const std::vector<glm::mat4> transforms = scene_state.model_transforms;

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        EXPECT_FALSE(request.filters.crop_ellipsoid.has_value());
        EXPECT_FALSE(request.filters.crop_box.has_value());
    }

    namespace {
        core::CropPolygonData makeCropPolygonData() {
            core::CropPolygonData data;
            data.vertices = {{-1.0f, -1.0f}, {1.0f, -1.0f}, {1.0f, 0.5f}, {0.0f, 1.0f}, {-1.0f, 0.5f}};
            data.half_depth = 0.75f;
            return data;
        }
    } // namespace

    TEST_F(SceneManagerRenderStateTest, CropPolygonSceneApiValidatesAndStaysOutOfBoundsAndDuplicates) {
        core::Scene scene;
        const auto splat = scene.addSplat("Model", makeTwoPointTestSplat(0.0f, 2.0f));
        glm::vec3 lo_before, hi_before;
        ASSERT_TRUE(scene.getNodeBounds(splat, lo_before, hi_before));

        const auto data = makeCropPolygonData();
        auto degenerate = data;
        degenerate.vertices = {{0.0f, 0.0f}, {1.0f, 1.0f}, {2.0f, 2.0f}};
        EXPECT_EQ(scene.addCropPolygon("Collinear", splat, degenerate), core::NULL_NODE);
        const auto group = scene.addGroup("Group");
        EXPECT_EQ(scene.addCropPolygon("Group polygon", group, data), core::NULL_NODE);

        const glm::mat4 far_away = glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(50.0f, 0.0f, 0.0f)),
                                              glm::vec3(10.0f));
        const auto polygon = scene.addCropPolygon("Model_crop_polygon", splat, data, far_away);
        ASSERT_NE(polygon, core::NULL_NODE);
        EXPECT_EQ(scene.addCropPolygon("Second", splat, data), polygon);
        EXPECT_EQ(scene.getCropPolygonForSplat(splat), polygon);
        EXPECT_EQ(scene.getNodeById(polygon)->local_transform.get(), far_away);
        ASSERT_NE(scene.getCropPolygonData(polygon), nullptr);
        EXPECT_EQ(scene.getCropPolygonData(polygon)->vertices, data.vertices);
        EXPECT_TRUE(scene.getCropPolygonData(polygon)->enabled);

        auto changed = data;
        changed.half_depth = 2.0f;
        changed.inverse = true;
        EXPECT_TRUE(scene.setCropPolygonData(polygon, changed));
        degenerate = changed;
        degenerate.half_depth = 0.0f;
        EXPECT_FALSE(scene.setCropPolygonData(polygon, degenerate));
        EXPECT_FLOAT_EQ(scene.getCropPolygonData(polygon)->half_depth, 2.0f);

        // The volume never counts towards its parent's bounds.
        glm::vec3 lo, hi;
        ASSERT_TRUE(scene.getNodeBounds(splat, lo, hi));
        EXPECT_EQ(lo, lo_before);
        EXPECT_EQ(hi, hi_before);
        const auto renderables = scene.getRenderableCropPolygons();
        ASSERT_EQ(renderables.size(), 1u);
        EXPECT_EQ(renderables.front().parent_splat_id, splat);

        // Drawn for one splat in one camera plane: duplicates start without it.
        const auto copy = scene.duplicateNode("Model");
        ASSERT_FALSE(copy.empty());
        EXPECT_EQ(scene.getCropPolygonForSplat(scene.getNodeIdByName(copy)), core::NULL_NODE);
        EXPECT_TRUE(scene.duplicateNode("Model_crop_polygon").empty());
        EXPECT_EQ(scene.getCropPolygonForSplat(splat), polygon);

        scene.removeNode("Model_crop_polygon", false);
        const auto restore = [&](std::unique_ptr<core::CropPolygonData> payload, const core::NodeId parent) {
            core::Scene::RestoreNodeDesc desc;
            desc.uuid = core::generate_uuid_v4();
            desc.type = core::NodeType::CROP_POLYGON;
            desc.name = "Restored polygon";
            desc.parent = parent;
            desc.crop_polygon = std::move(payload);
            return scene.restoreNodeWithUuid(std::move(desc));
        };
        EXPECT_EQ(restore(nullptr, splat), core::NULL_NODE);
        EXPECT_EQ(restore(std::make_unique<core::CropPolygonData>(degenerate), splat), core::NULL_NODE);
        EXPECT_EQ(restore(std::make_unique<core::CropPolygonData>(changed), group), core::NULL_NODE);
        const auto restored = restore(std::make_unique<core::CropPolygonData>(changed), splat);
        ASSERT_NE(restored, core::NULL_NODE);
        EXPECT_FLOAT_EQ(scene.getCropPolygonData(restored)->half_depth, 2.0f);
        EXPECT_TRUE(scene.getCropPolygonData(restored)->inverse);
    }

    TEST_F(SceneManagerRenderStateTest, CropPolygonReplacesTheOtherVolumesInOneUndoStep) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent = scene.addSplat("Model", makeTwoPointTestSplat(0.0f, 2.0f));
        ASSERT_TRUE(cap::ensureCropBox(manager, nullptr, parent));
        op::undoHistory().clear();

        auto data = makeCropPolygonData();
        data.enabled = false;
        const glm::mat4 transform = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 0.0f, 2.0f));
        const auto polygon = cap::createCropPolygon(manager, nullptr, parent, data, transform);
        ASSERT_TRUE(polygon) << polygon.error().user_message();
        EXPECT_EQ(scene.getCropBoxForSplat(parent), core::NULL_NODE);
        EXPECT_EQ(scene.getCropPolygonForSplat(parent), *polygon);
        EXPECT_TRUE(scene.getCropPolygonData(*polygon)->enabled);
        EXPECT_EQ(scene.getNodeById(*polygon)->local_transform.get(), transform);
        EXPECT_EQ(op::undoHistory().undoCount(), 1u);

        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_NE(scene.getCropBoxForSplat(parent), core::NULL_NODE);
        EXPECT_EQ(scene.getCropPolygonForSplat(parent), core::NULL_NODE);
        ASSERT_TRUE(op::undoHistory().redo().success);
        EXPECT_EQ(scene.getCropBoxForSplat(parent), core::NULL_NODE);
        const auto redone = scene.getCropPolygonForSplat(parent);
        ASSERT_NE(redone, core::NULL_NODE);
        EXPECT_EQ(scene.getCropPolygonData(redone)->vertices, data.vertices);

        for (const bool ellipsoid : {true, false}) {
            SCOPED_TRACE(ellipsoid ? "ellipsoid" : "box");
            op::undoHistory().clear();
            const auto replacement = ellipsoid ? cap::ensureEllipsoid(manager, nullptr, parent)
                                               : cap::ensureCropBox(manager, nullptr, parent);
            ASSERT_TRUE(replacement) << replacement.error();
            EXPECT_EQ(scene.getCropPolygonForSplat(parent), core::NULL_NODE);
            EXPECT_EQ(op::undoHistory().undoCount(), 1u);
            ASSERT_TRUE(op::undoHistory().undo().success);
            EXPECT_NE(scene.getCropPolygonForSplat(parent), core::NULL_NODE);
            EXPECT_EQ(scene.getEllipsoidForSplat(parent), core::NULL_NODE);
            EXPECT_EQ(scene.getCropBoxForSplat(parent), core::NULL_NODE);
        }

        const auto cloud = scene.addPointCloud("Cloud", makeTestPointCloud());
        EXPECT_TRUE(cap::createCropPolygon(manager, nullptr, cloud, data, glm::mat4(1.0f)));
        EXPECT_NE(scene.getCropPolygonForSplat(cloud), core::NULL_NODE);
    }

    // Catches a crop polygon on a point cloud that the point-cloud request leaves out, or keeps when disabled.
    TEST_F(SceneManagerRenderStateTest, PointCloudRequestCarriesTheSelectedCropPolygon) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto cloud = scene.addPointCloud("Cloud", makeTestPointCloud());
        auto data = makeCropPolygonData();
        data.inverse = true;
        const auto polygon = cap::createCropPolygon(manager, nullptr, cloud, data,
                                                    glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        ASSERT_TRUE(polygon) << polygon.error().user_message();
        manager.selectNode(*polygon);

        Viewport viewport(640, 480);
        RenderSettings settings;
        settings.desaturate_cropping = true;
        const auto request_for = [&](const SceneRenderState& scene_state) {
            const FrameContext ctx{
                .viewport = viewport,
                .scene_manager = &manager,
                .scene_state = scene_state,
                .settings = settings,
                .render_size = {640, 480},
            };
            return buildPointCloudRenderRequest(ctx, {640, 480}, scene_state.model_transforms);
        };
        const auto scene_state = manager.buildRenderState();
        ASSERT_EQ(scene_state.crop_polygons.size(), 1u);
        const auto request = request_for(scene_state);
        ASSERT_TRUE(request.filters.crop_polygon.has_value());
        EXPECT_FALSE(request.filters.crop_box.has_value());
        EXPECT_FALSE(request.filters.crop_ellipsoid.has_value());
        EXPECT_EQ(request.filters.crop_polygon->vertices, data.vertices);
        EXPECT_FLOAT_EQ(request.filters.crop_polygon->half_depth, data.half_depth);
        EXPECT_EQ(request.filters.crop_polygon->transform, glm::inverse(scene_state.crop_polygons.front().world_transform));
        EXPECT_TRUE(request.filters.crop_inverse);
        EXPECT_TRUE(request.filters.crop_desaturate);

        scene.getCropPolygonData(*polygon)->enabled = false;
        EXPECT_FALSE(request_for(manager.buildRenderState()).filters.crop_polygon.has_value());
    }

    // Catches a polygon apply that skips point clouds or cannot be undone: the cloud keeps only the points in the
    // prism, the polygon stops filtering it like an applied crop box, and one undo restores both.
    TEST_F(SceneManagerRenderStateTest, CropPolygonApplyFiltersAPointCloudInOneUndoStep) {
        using lfs::core::Device;
        using lfs::core::Tensor;
        SceneManager manager;
        auto& scene = manager.getScene();
        // In the bottom arm of an L, in its notch, above its slab, in its upper arm.
        const std::vector<float> means{0.5f, -0.5f, 0.0f, 0.5f, 0.5f, 0.0f, -0.5f, -0.5f, 2.0f, -0.5f, 0.5f, 0.0f};
        const auto cloud = scene.addPointCloud(
            "Cloud", std::make_shared<lfs::core::PointCloud>(Tensor::from_vector(means, {size_t{4}, size_t{3}}, Device::CPU),
                                                             Tensor::zeros({size_t{4}, size_t{3}}, Device::CPU)));
        core::CropPolygonData data;
        data.vertices = {{-1.0f, -1.0f}, {1.0f, -1.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 1.0f}, {-1.0f, 1.0f}};
        data.half_depth = 0.5f;
        const auto polygon = cap::createCropPolygon(manager, nullptr, cloud, data, glm::mat4(1.0f));
        ASSERT_TRUE(polygon) << polygon.error().user_message();
        op::undoHistory().clear();

        lfs::core::events::cmd::CropPLYPolygon{
            .world_transform = scene_coords::nodeDataWorldTransform(scene, *polygon),
            .vertices = data.vertices,
            .half_depth = data.half_depth,
            .inverse = false,
            .target_node_id = cloud}
            .emit();
        const auto points = [&] { return scene.getNodeById(cloud)->point_cloud->means.cpu().to_vector(); };
        EXPECT_EQ(points(), (std::vector<float>{0.5f, -0.5f, 0.0f, -0.5f, 0.5f, 0.0f}));
        EXPECT_FALSE(scene.getCropPolygonData(*polygon)->enabled);
        EXPECT_EQ(op::undoHistory().undoCount(), 1u);

        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(points(), means);
        const auto restored = scene.getCropPolygonForSplat(cloud);
        ASSERT_NE(restored, core::NULL_NODE);
        EXPECT_TRUE(scene.getCropPolygonData(restored)->enabled);
        ASSERT_TRUE(op::undoHistory().redo().success);
        EXPECT_EQ(points().size(), 6u);
    }

    namespace {
        // 200 points in [-1, 1]^3 around (2, 0, 2) and one outlier far out on +x,
        // so the trimmed bounds differ from the full ones.
        std::unique_ptr<core::SplatData> makeCropPolygonFitSplat() {
            using core::DataType;
            using core::Device;
            using core::Tensor;
            constexpr size_t count = 201;
            std::vector<float> means;
            means.reserve(count * 3);
            for (size_t i = 0; i + 1 < count; ++i) {
                const float t = static_cast<float>(i) / static_cast<float>(count - 2);
                means.insert(means.end(), {2.0f + std::cos(t * 37.0f), std::sin(t * 23.0f), 2.0f + (2.0f * t - 1.0f)});
            }
            means.insert(means.end(), {40.0f, 0.0f, 2.0f});
            std::vector<float> rotation(count * 4, 0.0f);
            for (size_t i = 0; i < count; ++i)
                rotation[i * 4] = 1.0f;
            return std::make_unique<core::SplatData>(
                0, Tensor::from_vector(means, {count, size_t{3}}, Device::CPU),
                Tensor::zeros({count, size_t{1}, size_t{3}}, Device::CPU, DataType::Float32),
                Tensor::zeros({count, size_t{0}, size_t{3}}, Device::CPU, DataType::Float32),
                Tensor::zeros({count, size_t{3}}, Device::CPU, DataType::Float32),
                Tensor::from_vector(rotation, {count, size_t{4}}, Device::CPU),
                Tensor::zeros({count, size_t{1}}, Device::CPU, DataType::Float32), 1.0f);
        }

        glm::vec3 columnLengths(const glm::mat4& m) {
            return {glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2]))};
        }
    } // namespace

    // Fit keeps the outline and the rotation and stretches each local axis so the
    // prism's box is the bounds seen from the unscaled polygon frame; Reset goes
    // back to scale 1 in place. Each is one undo step.
    TEST_F(SceneManagerRenderStateTest, CropPolygonFitTrimAndResetKeepOutlineAndRotation) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent = scene.addSplat("Model", makeCropPolygonFitSplat());
        const auto data = makeCropPolygonData();
        const glm::mat4 drawn =
            glm::scale(glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, -2.0f, 0.5f)),
                                   glm::radians(30.0f), glm::normalize(glm::vec3(1.0f, 1.0f, 0.0f))),
                       glm::vec3(2.0f, 0.5f, 3.0f));
        const auto polygon = scene.addCropPolygon("Model_crop_polygon", parent, data, drawn);
        ASSERT_NE(polygon, core::NULL_NODE);
        op::undoHistory().clear();

        const glm::mat3 rotation(glm::normalize(glm::vec3(drawn[0])), glm::normalize(glm::vec3(drawn[1])),
                                 glm::normalize(glm::vec3(drawn[2])));
        const glm::vec3 prism_half(core::crop_polygon::outlineHalfExtents(data.vertices), data.half_depth);
        const auto transform = [&] { return scene.getNodeById(polygon)->local_transform.get(); };
        const auto expectFittedTo = [&](const bool trimmed) {
            glm::vec3 lo_bounds, hi_bounds;
            ASSERT_TRUE(core::compute_bounds(*scene.getNodeById(parent)->model, lo_bounds, hi_bounds, 0.0f, trimmed));
            glm::vec3 lo(std::numeric_limits<float>::max());
            glm::vec3 hi(std::numeric_limits<float>::lowest());
            for (int corner = 0; corner < 8; ++corner) {
                const glm::vec3 point(corner & 1 ? hi_bounds.x : lo_bounds.x, corner & 2 ? hi_bounds.y : lo_bounds.y,
                                      corner & 4 ? hi_bounds.z : lo_bounds.z);
                const glm::vec3 local = glm::transpose(rotation) * (point - glm::vec3(drawn[3]));
                lo = glm::min(lo, local);
                hi = glm::max(hi, local);
            }
            const glm::mat4 fitted = transform();
            for (int axis = 0; axis < 3; ++axis) {
                EXPECT_NEAR(glm::dot(glm::normalize(glm::vec3(fitted[axis])), rotation[axis]), 1.0f, 1e-5f);
                EXPECT_NEAR(columnLengths(fitted)[axis] * prism_half[axis], (hi[axis] - lo[axis]) * 0.5f, 1e-3f);
            }
            const glm::vec3 centre = glm::transpose(rotation) * (glm::vec3(fitted[3]) - glm::vec3(drawn[3]));
            for (int axis = 0; axis < 3; ++axis)
                EXPECT_NEAR(centre[axis], (lo[axis] + hi[axis]) * 0.5f, 1e-3f);
            EXPECT_EQ(scene.getCropPolygonData(polygon)->vertices, data.vertices);
            EXPECT_EQ(scene.getCropPolygonData(polygon)->half_depth, data.half_depth);
        };

        ASSERT_TRUE(cap::fitCropPolygonToParent(manager, nullptr, polygon, false));
        expectFittedTo(false);
        const glm::mat4 full = transform();
        EXPECT_EQ(op::undoHistory().undoCount(), 1u);
        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(transform(), drawn);
        ASSERT_TRUE(op::undoHistory().redo().success);
        EXPECT_EQ(transform(), full);

        ASSERT_TRUE(cap::fitCropPolygonToParent(manager, nullptr, polygon, true));
        expectFittedTo(true);
        EXPECT_LT(columnLengths(transform()).x * prism_half.x, columnLengths(full).x * prism_half.x * 0.5f);
        EXPECT_EQ(op::undoHistory().undoCount(), 2u);

        const glm::mat4 trimmed = transform();
        ASSERT_TRUE(cap::resetCropPolygon(manager, nullptr, polygon));
        const glm::mat4 reset = transform();
        for (int axis = 0; axis < 3; ++axis) {
            EXPECT_NEAR(columnLengths(reset)[axis], 1.0f, 1e-5f);
            EXPECT_NEAR(glm::dot(glm::vec3(reset[axis]), rotation[axis]), 1.0f, 1e-5f);
        }
        EXPECT_EQ(reset[3], trimmed[3]);
        EXPECT_EQ(op::undoHistory().undoCount(), 3u);
        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(transform(), trimmed);
        EXPECT_EQ(scene.getCropPolygonData(polygon)->vertices, data.vertices);

        // The polygon functions refuse other node types.
        const auto cloud = scene.addPointCloud("Cloud", makeTestPointCloud());
        EXPECT_FALSE(cap::fitCropPolygonToParent(manager, nullptr, cloud, false));
        EXPECT_FALSE(cap::resetCropPolygon(manager, nullptr, parent));

        // A point cloud's polygon fits to the cloud's bounds, x in [0, 1].
        const auto cloud_polygon = scene.addCropPolygon("Cloud_crop_polygon", cloud, data);
        ASSERT_NE(cloud_polygon, core::NULL_NODE);
        ASSERT_TRUE(cap::fitCropPolygonToParent(manager, nullptr, cloud_polygon, false));
        const glm::mat4 cloud_fit = scene.getNodeById(cloud_polygon)->local_transform.get();
        EXPECT_NEAR(cloud_fit[3].x, 0.5f, 1e-5f);
        EXPECT_NEAR(columnLengths(cloud_fit).x * prism_half.x, 0.5f, 1e-5f);
    }

    // Moving, inserting and removing a vertex re-centres the outline on the node
    // origin and moves the node to compensate: no other vertex moves in the world.
    TEST_F(SceneManagerRenderStateTest, CropPolygonOutlineEditsKeepTheOtherVerticesInPlace) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent = scene.addSplat("Model", makeTwoPointTestSplat(0.0f, 2.0f));
        scene.setNodeTransform(parent, glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(0.5f, 1.0f, -2.0f)),
                                                   glm::radians(20.0f), glm::vec3(0.0f, 0.0f, 1.0f)));
        const auto data = makeCropPolygonData();
        const auto polygon = scene.addCropPolygon(
            "Model_crop_polygon", parent, data,
            glm::scale(glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, -1.0f, 3.0f)), glm::radians(40.0f),
                                   glm::normalize(glm::vec3(1.0f, 0.0f, 1.0f))),
                       glm::vec3(2.0f, 0.5f, 1.5f)));
        ASSERT_NE(polygon, core::NULL_NODE);
        op::undoHistory().clear();

        const auto world = [&] {
            std::vector<glm::vec3> points;
            for (const glm::vec2& vertex : scene.getCropPolygonData(polygon)->vertices)
                points.emplace_back(scene.getWorldTransform(polygon) * glm::vec4(vertex, data.half_depth, 1.0f));
            return points;
        };
        const auto expectCentred = [&] {
            const auto& vertices = scene.getCropPolygonData(polygon)->vertices;
            glm::vec2 lo(std::numeric_limits<float>::max());
            glm::vec2 hi(std::numeric_limits<float>::lowest());
            for (const glm::vec2& vertex : vertices) {
                lo = glm::min(lo, vertex);
                hi = glm::max(hi, vertex);
            }
            EXPECT_NEAR(lo.x + hi.x, 0.0f, 1e-5f);
            EXPECT_NEAR(lo.y + hi.y, 0.0f, 1e-5f);
        };
        const auto expectNearPoint = [](const glm::vec3& actual, const glm::vec3& expected) {
            EXPECT_NEAR(glm::distance(actual, expected), 0.0f, 1e-4f);
        };
        const auto local_to_world = scene.getWorldTransform(polygon);
        const auto at = [&](const glm::vec2 local) {
            return glm::vec3(local_to_world * glm::vec4(local, data.half_depth, 1.0f));
        };
        const auto before = world();
        const glm::mat4 drawn = scene.getNodeById(polygon)->local_transform.get();

        // Move vertex 1 out to the right: the outline's box grows and shifts.
        auto moved = data.vertices;
        moved[1] = {2.5f, -1.0f};
        ASSERT_TRUE(cap::setCropPolygonOutline(manager, nullptr, polygon, moved));
        expectCentred();
        auto after = world();
        ASSERT_EQ(after.size(), before.size());
        for (size_t i = 0; i < after.size(); ++i)
            expectNearPoint(after[i], i == 1 ? at(moved[1]) : before[i]);
        EXPECT_NE(scene.getNodeById(polygon)->local_transform.get(), drawn);
        EXPECT_EQ(op::undoHistory().undoCount(), 1u);
        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(scene.getCropPolygonData(polygon)->vertices, data.vertices);
        EXPECT_EQ(scene.getNodeById(polygon)->local_transform.get(), drawn);

        // Insert a vertex above the edge from vertex 2 to vertex 3.
        auto inserted = data.vertices;
        inserted.insert(inserted.begin() + 3, glm::vec2(0.75f, 1.75f));
        ASSERT_TRUE(cap::setCropPolygonOutline(manager, nullptr, polygon, inserted));
        expectCentred();
        after = world();
        ASSERT_EQ(after.size(), before.size() + 1);
        for (size_t i = 0; i < after.size(); ++i)
            expectNearPoint(after[i], i == 3 ? at(inserted[3]) : before[i < 3 ? i : i - 1]);
        ASSERT_TRUE(op::undoHistory().undo().success);

        // Remove the top vertex: the box shrinks and the rest stay put.
        auto removed = data.vertices;
        removed.erase(removed.begin() + 3);
        ASSERT_TRUE(cap::setCropPolygonOutline(manager, nullptr, polygon, removed));
        expectCentred();
        after = world();
        ASSERT_EQ(after.size(), before.size() - 1);
        for (size_t i = 0; i < after.size(); ++i)
            expectNearPoint(after[i], before[i < 3 ? i : i + 1]);
        EXPECT_EQ(op::undoHistory().undoCount(), 1u);
        ASSERT_TRUE(op::undoHistory().undo().success);
        EXPECT_EQ(scene.getCropPolygonData(polygon)->vertices, data.vertices);
        EXPECT_EQ(scene.getNodeById(polygon)->local_transform.get(), drawn);

        // Invalid outlines leave the polygon and the history alone.
        std::vector<glm::vec2> too_many(core::kMaxCropPolygonVertices + 1);
        for (size_t i = 0; i < too_many.size(); ++i)
            too_many[i] = {std::cos(0.09f * static_cast<float>(i)), std::sin(0.09f * static_cast<float>(i))};
        for (const auto& invalid : {std::vector<glm::vec2>{{-1.0f, -1.0f}, {1.0f, -1.0f}},
                                    std::vector<glm::vec2>{{0.0f, 0.0f}, {1.0f, 1.0f}, {2.0f, 2.0f}},
                                    std::vector<glm::vec2>{{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}, {0.0f, 0.0f}},
                                    too_many}) {
            EXPECT_FALSE(cap::setCropPolygonOutline(manager, nullptr, polygon, invalid));
        }
        EXPECT_EQ(scene.getCropPolygonData(polygon)->vertices, data.vertices);
        EXPECT_EQ(scene.getNodeById(polygon)->local_transform.get(), drawn);
        EXPECT_EQ(op::undoHistory().undoCount(), 0u);
        EXPECT_FALSE(cap::setCropPolygonOutline(manager, nullptr, parent, data.vertices));
    }

    TEST_F(SceneManagerRenderStateTest, ViewportRequestCarriesEnabledCropPolygonsAndTheLiveTransform) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent = scene.addSplat("Model", makeTwoPointTestSplat(0.0f, 2.0f));
        auto data = makeCropPolygonData();
        data.inverse = true;
        const auto polygon = scene.addCropPolygon(
            "Model_crop_polygon", parent, data, glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 2.0f, 3.0f)));
        ASSERT_NE(polygon, core::NULL_NODE);

        Viewport viewport(640, 480);
        RenderSettings settings;
        settings.desaturate_cropping = true;
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = manager.buildRenderState(),
            .settings = settings,
            .render_size = {640, 480},
        };
        ASSERT_EQ(ctx.scene_state.crop_polygons.size(), 1u);
        const auto& renderable = ctx.scene_state.crop_polygons.front();

        auto request = buildViewportRenderRequest(ctx, {640, 480}, nullptr, std::nullopt);
        ASSERT_EQ(request.filters.crop_polygon_regions.size(), 1u);
        const auto& region = request.filters.crop_polygon_regions.front();
        EXPECT_EQ(region.bounds.vertices, data.vertices);
        EXPECT_FLOAT_EQ(region.bounds.half_depth, data.half_depth);
        EXPECT_EQ(region.bounds.transform, glm::inverse(renderable.world_transform));
        EXPECT_TRUE(region.inverse);
        EXPECT_TRUE(region.desaturate);
        EXPECT_EQ(region.parent_node_index, renderable.parent_node_index);

        // A crop tool drag previews its pending transform in place of the stored one.
        const glm::mat4 live = glm::scale(renderable.world_transform, glm::vec3(1.0f, 1.0f, 3.0f));
        ctx.gizmo.crop_polygon_active = true;
        ctx.gizmo.crop_polygon_vertices = data.vertices;
        ctx.gizmo.crop_polygon_half_depth = data.half_depth;
        ctx.gizmo.crop_polygon_transform = live;
        ctx.gizmo.crop_polygon_parent_node_index = renderable.parent_node_index;
        request = buildViewportRenderRequest(ctx, {640, 480}, nullptr, std::nullopt);
        ASSERT_EQ(request.filters.crop_polygon_regions.size(), 1u);
        EXPECT_EQ(request.filters.crop_polygon_regions.front().bounds.transform, glm::inverse(live));
        EXPECT_TRUE(request.filters.crop_polygon_regions.front().inverse);

        scene.getCropPolygonData(polygon)->enabled = false;
        ctx.gizmo = {};
        ctx.scene_state = manager.buildRenderState();
        EXPECT_TRUE(buildViewportRenderRequest(ctx, {640, 480}, nullptr, std::nullopt)
                        .filters.crop_polygon_regions.empty());
    }

    TEST_F(SceneManagerRenderStateTest, LiveCropToolPreviewKeepsTheEditedVolumesInverse) {
        for (const bool point_cloud : {false, true}) {
            for (const bool ellipsoid : {false, true}) {
                SCOPED_TRACE(std::string(point_cloud ? "point cloud " : "splat ") + (ellipsoid ? "ellipsoid" : "box"));
                SceneManager manager;
                auto& scene = manager.getScene();
                const auto parent = point_cloud ? scene.addPointCloud("Model", makeTestPointCloud())
                                                : scene.addSplat("Model", makeTwoPointTestSplat(0.0f, 2.0f));
                const auto volume = ellipsoid ? cap::ensureEllipsoid(manager, nullptr, parent)
                                              : cap::ensureCropBox(manager, nullptr, parent);
                ASSERT_TRUE(volume) << volume.error();
                manager.selectNode(*volume);

                const auto set_inverse = [&](const bool inverse) {
                    if (ellipsoid) {
                        cap::EllipsoidUpdate update;
                        update.has_inverse = true;
                        update.inverse = inverse;
                        ASSERT_TRUE(cap::updateEllipsoid(manager, nullptr, *volume, update));
                    } else {
                        cap::CropBoxUpdate update;
                        update.has_inverse = true;
                        update.inverse = inverse;
                        ASSERT_TRUE(cap::updateCropBox(manager, nullptr, *volume, update));
                    }
                };

                Viewport viewport(640, 480);
                RenderSettings settings;
                for (const bool inverse : {true, false}) {
                    SCOPED_TRACE(inverse ? "inverted" : "not inverted");
                    set_inverse(inverse);
                    FrameContext ctx{
                        .viewport = viewport,
                        .scene_manager = &manager,
                        .scene_state = manager.buildRenderState(),
                        .settings = settings,
                        .render_size = {640, 480},
                    };
                    // The crop tool's live preview of the selected volume, as GizmoManager publishes it.
                    int parent_index = -1;
                    if (ellipsoid) {
                        ASSERT_EQ(ctx.scene_state.ellipsoids.size(), 1u);
                        const auto& renderable = ctx.scene_state.ellipsoids.front();
                        parent_index = renderable.parent_node_index;
                        ctx.gizmo.ellipsoid_active = ctx.gizmo.ellipsoid_affects_render = true;
                        ctx.gizmo.ellipsoid_radii = renderable.data->radii;
                        ctx.gizmo.ellipsoid_transform = renderable.world_transform;
                        ctx.gizmo.ellipsoid_parent_node_index = parent_index;
                    } else {
                        ASSERT_EQ(ctx.scene_state.cropboxes.size(), 1u);
                        const auto& renderable = ctx.scene_state.cropboxes.front();
                        parent_index = renderable.parent_node_index;
                        ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
                        ctx.gizmo.cropbox_min = renderable.data->min;
                        ctx.gizmo.cropbox_max = renderable.data->max;
                        ctx.gizmo.cropbox_transform = renderable.world_transform;
                        ctx.gizmo.cropbox_parent_node_index = parent_index;
                    }
                    const std::vector<glm::mat4> transforms = ctx.scene_state.model_transforms;

                    if (point_cloud) {
                        EXPECT_EQ(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).filters.crop_inverse,
                                  inverse);
                        const auto* const node = scene.getNodeById(parent);
                        EXPECT_EQ(buildPointCloudNodeRenderRequest(ctx, scene, *node, {640, 480}, transforms)
                                      .filters.crop_inverse,
                                  inverse);
                        continue;
                    }
                    ASSERT_GE(parent_index, 0);
                    const auto request = buildViewportRenderRequest(ctx, {640, 480});
                    if (ellipsoid) {
                        ASSERT_EQ(request.filters.ellipsoid_regions.size(), 1u);
                        EXPECT_EQ(request.filters.ellipsoid_regions.front().inverse, inverse);
                    } else {
                        ASSERT_EQ(request.filters.crop_regions.size(), 1u);
                        EXPECT_EQ(request.filters.crop_regions.front().inverse, inverse);
                    }
                }
            }
        }
    }

    // A multi-node drag selects one owner's box while the gizmo previews another's, and point clouds
    // share the owner index -1: the preview must never take another owner's inverse.
    TEST_F(SceneManagerRenderStateTest, LiveCropToolPreviewNeverTakesAnotherOwnersInverse) {
        for (const bool point_cloud : {false, true}) {
            SCOPED_TRACE(point_cloud ? "point cloud" : "splat");
            SceneManager manager;
            auto& scene = manager.getScene();
            const auto add_owner = [&](const std::string& name) {
                return point_cloud ? scene.addPointCloud(name, makeTestPointCloud())
                                   : scene.addSplat(name, makeTwoPointTestSplat(0.0f, 2.0f));
            };
            const auto first = add_owner("First");
            const auto second = add_owner("Second");
            const auto first_box = cap::ensureCropBox(manager, nullptr, first);
            ASSERT_TRUE(first_box) << first_box.error();
            const auto second_box = cap::ensureCropBox(manager, nullptr, second);
            ASSERT_TRUE(second_box) << second_box.error();
            scene.getNodeById(*first_box)->cropbox->inverse = true;
            if (point_cloud)
                manager.clearSelection();
            else
                manager.selectNode(*first_box);

            Viewport viewport(640, 480);
            RenderSettings settings;
            FrameContext ctx{
                .viewport = viewport,
                .scene_manager = &manager,
                .scene_state = manager.buildRenderState(),
                .settings = settings,
                .render_size = {640, 480},
            };
            const int second_index = scene.getVisibleNodeIndex(second);
            ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
            ctx.gizmo.cropbox_min = glm::vec3(-1.0f);
            ctx.gizmo.cropbox_max = glm::vec3(1.0f);
            ctx.gizmo.cropbox_parent_node_index = second_index;

            if (point_cloud) {
                const std::vector<glm::mat4> transforms = ctx.scene_state.model_transforms;
                EXPECT_FALSE(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).filters.crop_inverse);
                continue;
            }
            const auto request = buildViewportRenderRequest(ctx, {640, 480});
            ASSERT_EQ(request.filters.crop_regions.size(), 2u);
            for (const auto& region : request.filters.crop_regions)
                EXPECT_EQ(region.inverse, region.parent_node_index != second_index);
        }
    }

    // A hidden node shares the owner index -1 with every point cloud. With nothing selected it must
    // not count as the edited owner's volume.
    TEST_F(SceneManagerRenderStateTest, LiveCropToolPreviewIgnoresHiddenOwnersForInverse) {
        for (const bool ellipsoid : {false, true}) {
            SCOPED_TRACE(ellipsoid ? "ellipsoid" : "box");
            SceneManager manager;
            auto& scene = manager.getScene();
            const auto visible = scene.addPointCloud("Visible", makeTestPointCloud());
            const auto hidden = scene.addPointCloud("Hidden", makeTestPointCloud());
            const auto add_volume = [&](const core::NodeId owner) {
                return ellipsoid ? cap::ensureEllipsoid(manager, nullptr, owner)
                                 : cap::ensureCropBox(manager, nullptr, owner);
            };
            const auto edited = add_volume(visible);
            ASSERT_TRUE(edited) << edited.error();
            const auto other = add_volume(hidden);
            ASSERT_TRUE(other) << other.error();
            if (ellipsoid)
                scene.getNodeById(*edited)->ellipsoid->inverse = true;
            else
                scene.getNodeById(*edited)->cropbox->inverse = true;
            scene.setNodeVisibility(hidden, false);
            manager.clearSelection();

            Viewport viewport(640, 480);
            RenderSettings settings;
            FrameContext ctx{
                .viewport = viewport,
                .scene_manager = &manager,
                .scene_state = manager.buildRenderState(),
                .settings = settings,
                .render_size = {640, 480},
            };
            // The hidden node's volume is still part of the render state.
            ASSERT_EQ(ellipsoid ? ctx.scene_state.ellipsoids.size() : ctx.scene_state.cropboxes.size(), 2u);
            if (ellipsoid) {
                ctx.gizmo.ellipsoid_active = ctx.gizmo.ellipsoid_affects_render = true;
                ctx.gizmo.ellipsoid_parent_node_index = -1;
            } else {
                ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
                ctx.gizmo.cropbox_parent_node_index = -1;
            }
            const std::vector<glm::mat4> transforms = ctx.scene_state.model_transforms;
            EXPECT_TRUE(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).filters.crop_inverse);
        }
    }

    // While the dataset ROI is edited, a hidden node's box must not let the ROI bounds hide points.
    TEST_F(SceneManagerRenderStateTest, HiddenOwnersDoNotLetAnEditedRoiFilterPoints) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto cloud = scene.addPointCloud("Dataset Cloud", makeTestPointCloud(), scene.addDataset("Dataset"));
        ASSERT_NE(cloud, core::NULL_NODE);
        const auto roi = cap::ensureCropBox(manager, nullptr, cloud, core::CropRole::Primary);
        ASSERT_TRUE(roi) << roi.error();
        const auto hidden = scene.addPointCloud("Hidden", makeTestPointCloud());
        const auto hidden_box = cap::ensureCropBox(manager, nullptr, hidden);
        ASSERT_TRUE(hidden_box) << hidden_box.error();
        scene.setNodeVisibility(hidden, false);
        manager.clearSelection();

        Viewport viewport(640, 480);
        RenderSettings settings;
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = manager.buildRenderState(),
            .settings = settings,
            .render_size = {640, 480},
        };
        ASSERT_EQ(ctx.scene_state.cropboxes.size(), 2u);
        ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
        ctx.gizmo.cropbox_min = glm::vec3(-1.0f);
        ctx.gizmo.cropbox_max = glm::vec3(1.0f);
        ctx.gizmo.cropbox_parent_node_index = -1;
        const std::vector<glm::mat4> transforms = ctx.scene_state.model_transforms;
        EXPECT_FALSE(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).filters.crop_box);
    }

    // The crop tool names the volume it previews, so the selection does not have to.
    TEST_F(SceneManagerRenderStateTest, EditedTrainingRoiIsNotPreviewedWithoutItsSelection) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model = scene.addSplat("Training model", makeTestSplat(0.0f));
        scene.setTrainingModelNode(model);
        const auto roi = scene.addCropBox("Training ROI", model);
        ASSERT_NE(roi, core::NULL_NODE);
        scene.getCropBoxData(roi)->enabled = true;
        manager.clearSelection();

        Viewport viewport(640, 480);
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = manager.buildRenderState(),
            .settings = RenderSettings{},
            .render_size = {640, 480},
        };
        ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
        ctx.gizmo.cropbox_min = glm::vec3(-1.0f);
        ctx.gizmo.cropbox_max = glm::vec3(1.0f);
        ctx.gizmo.cropbox_parent_node_index = scene.getVisibleNodeIndex(model);
        ctx.gizmo.cropbox_node_id = roi;
        EXPECT_TRUE(buildViewportRenderRequest(ctx, {640, 480}).filters.crop_regions.empty());
    }

    TEST_F(SceneManagerRenderStateTest, EditedDatasetRoiNeverHidesPointsBesideADisabledCrop) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto cloud = scene.addPointCloud("Dataset Cloud", makeTestPointCloud(), scene.addDataset("Dataset"));
        ASSERT_NE(cloud, core::NULL_NODE);
        const auto roi = cap::ensureCropBox(manager, nullptr, cloud, core::CropRole::Primary);
        ASSERT_TRUE(roi) << roi.error();
        const auto crop = cap::ensureCropBox(manager, nullptr, cloud, core::CropRole::Secondary);
        ASSERT_TRUE(crop) << crop.error();
        scene.getNodeById(*crop)->cropbox->enabled = false;
        manager.clearSelection();

        Viewport viewport(640, 480);
        RenderSettings settings;
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = manager.buildRenderState(),
            .settings = settings,
            .render_size = {640, 480},
        };
        ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
        ctx.gizmo.cropbox_min = glm::vec3(-1.0f);
        ctx.gizmo.cropbox_max = glm::vec3(1.0f);
        ctx.gizmo.cropbox_parent_node_index = -1;
        ctx.gizmo.cropbox_node_id = *roi;
        const std::vector<glm::mat4> transforms = ctx.scene_state.model_transforms;
        EXPECT_FALSE(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).filters.crop_box);
        EXPECT_FALSE(buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(cloud), {640, 480}, transforms)
                         .filters.crop_box);
    }

    // Two visible point clouds share the owner index -1; the edited volume's own inverse applies.
    TEST_F(SceneManagerRenderStateTest, LiveCropToolPreviewTakesTheEditedVolumeAmongPointClouds) {
        for (const bool ellipsoid : {false, true}) {
            SCOPED_TRACE(ellipsoid ? "ellipsoid" : "box");
            SceneManager manager;
            auto& scene = manager.getScene();
            const auto first = scene.addPointCloud("First", makeTestPointCloud());
            const auto second = scene.addPointCloud("Second", makeTestPointCloud());
            const auto add_volume = [&](const core::NodeId owner) {
                return ellipsoid ? cap::ensureEllipsoid(manager, nullptr, owner)
                                 : cap::ensureCropBox(manager, nullptr, owner);
            };
            const auto edited = add_volume(first);
            ASSERT_TRUE(edited) << edited.error();
            const auto other = add_volume(second);
            ASSERT_TRUE(other) << other.error();
            if (ellipsoid)
                scene.getNodeById(*edited)->ellipsoid->inverse = true;
            else
                scene.getNodeById(*edited)->cropbox->inverse = true;
            // The selection names the other cloud's volume; the preview is still the edited one's.
            manager.selectNode(*other);

            Viewport viewport(640, 480);
            RenderSettings settings;
            FrameContext ctx{
                .viewport = viewport,
                .scene_manager = &manager,
                .scene_state = manager.buildRenderState(),
                .settings = settings,
                .render_size = {640, 480},
            };
            if (ellipsoid) {
                ctx.gizmo.ellipsoid_active = ctx.gizmo.ellipsoid_affects_render = true;
                ctx.gizmo.ellipsoid_parent_node_index = -1;
                ctx.gizmo.ellipsoid_node_id = *edited;
            } else {
                ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
                ctx.gizmo.cropbox_parent_node_index = -1;
                ctx.gizmo.cropbox_node_id = *edited;
            }
            const std::vector<glm::mat4> transforms = ctx.scene_state.model_transforms;
            EXPECT_TRUE(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).filters.crop_inverse);
            EXPECT_TRUE(buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(first), {640, 480}, transforms)
                            .filters.crop_inverse);
        }
    }

    TEST_F(SceneManagerRenderStateTest, LiveCropPolygonPreviewTakesTheEditedPolygonsInverse) {
        SceneManager manager;
        auto& scene = manager.getScene();
        core::CropPolygonData data;
        data.vertices = {{-1.f, -1.f}, {1.f, -1.f}, {0.f, 1.f}};
        data.half_depth = 1.f;
        data.enabled = true;
        data.inverse = true;
        const auto first = scene.addPointCloud("First", makeTestPointCloud());
        const auto edited = scene.addCropPolygon("First polygon", first, data);
        ASSERT_NE(edited, core::NULL_NODE);
        data.inverse = false;
        const auto second = scene.addPointCloud("Second", makeTestPointCloud());
        const auto other = scene.addCropPolygon("Second polygon", second, data);
        ASSERT_NE(other, core::NULL_NODE);
        manager.selectNode(other);

        Viewport viewport(640, 480);
        RenderSettings settings;
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = manager.buildRenderState(),
            .settings = settings,
            .render_size = {640, 480},
        };
        ctx.gizmo.crop_polygon_active = ctx.gizmo.crop_polygon_affects_render = true;
        ctx.gizmo.crop_polygon_vertices = data.vertices;
        ctx.gizmo.crop_polygon_parent_node_index = -1;
        ctx.gizmo.crop_polygon_node_id = edited;
        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, ctx.scene_state.model_transforms);
        ASSERT_TRUE(request.filters.crop_polygon);
        EXPECT_TRUE(request.filters.crop_inverse);
    }

    TEST_F(SceneManagerRenderStateTest, EditedTrainingRoiPolygonIsNotPreviewedWithoutItsSelection) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto model = scene.addSplat("Training model", makeTestSplat(0.0f));
        scene.setTrainingModelNode(model);
        core::CropPolygonData data;
        data.vertices = {{-1.f, -1.f}, {1.f, -1.f}, {0.f, 1.f}};
        data.half_depth = 1.f;
        data.enabled = true;
        const auto roi = scene.addCropPolygon("Training ROI polygon", model, data);
        ASSERT_NE(roi, core::NULL_NODE);
        manager.clearSelection();

        Viewport viewport(640, 480);
        FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = manager.buildRenderState(),
            .settings = RenderSettings{},
            .render_size = {640, 480},
        };
        ctx.gizmo.crop_polygon_active = ctx.gizmo.crop_polygon_affects_render = true;
        ctx.gizmo.crop_polygon_vertices = data.vertices;
        ctx.gizmo.crop_polygon_parent_node_index = scene.getVisibleNodeIndex(model);
        ctx.gizmo.crop_polygon_node_id = roi;
        EXPECT_TRUE(buildViewportRenderRequest(ctx, {640, 480}).filters.crop_polygon_regions.empty());
    }

    // A cleared preview must not keep naming a volume when it is re-armed.
    TEST_F(RenderingManagerEventsTest, ClearingAVolumePreviewForgetsItsNode) {
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        manager.setCropboxGizmoState(true, glm::vec3(-1.0f), glm::vec3(1.0f), glm::mat4(1.0f), true, 0, 7);
        manager.setEllipsoidGizmoState(true, glm::vec3(1.0f), glm::mat4(1.0f), true, 0, 8);
        manager.setCropPolygonGizmoState(true, {}, 1.0f, glm::mat4(1.0f), true, 0, 9);
        auto state = manager.getGizmoState();
        EXPECT_EQ(state.cropbox_node_id, 7);
        EXPECT_EQ(state.ellipsoid_node_id, 8);
        EXPECT_EQ(state.crop_polygon_node_id, 9);

        for (const bool active : {false, true}) {
            manager.setCropboxGizmoActive(active);
            manager.setEllipsoidGizmoActive(active);
            manager.setCropPolygonGizmoActive(active);
        }
        state = manager.getGizmoState();
        EXPECT_EQ(state.cropbox_node_id, core::NULL_NODE);
        EXPECT_EQ(state.ellipsoid_node_id, core::NULL_NODE);
        EXPECT_EQ(state.crop_polygon_node_id, core::NULL_NODE);
    }

    // The polygon slots follow the 207-slot table the Metal viewport's tensor projector reads, which keeps its layout.
    TEST(VksplatOverlayParamsTest, CropPolygonSlotsPackDenselyAfterTheSharedTable) {
        namespace ov = detail;
        static_assert(ov::ParamCount == 207 && ov::ViewWindow == 206);
        static_assert(ov::CropPolygonBase == ov::ParamCount);
        static_assert(ov::CropPolygonParamStride == ov::CropPolygonVertices + core::kMaxCropPolygonVertices / 2);
        static_assert(ov::TableParamCount == ov::CropPolygonBase + ov::CropPolygonParamStride * ov::CropPolygonCount);
        static_assert(ov::RevealParams == ov::TableParamCount);

        const glm::mat4 transform =
            glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, -2.0f, 3.0f)), glm::vec3(2.0f, 3.0f, 4.0f));
        const auto region = [&](std::vector<glm::vec2> vertices, const bool inverse, const int parent) {
            return lfs::rendering::GaussianScopedCropPolygonFilter{
                .bounds = {.vertices = std::move(vertices), .half_depth = 0.5f, .transform = transform},
                .inverse = inverse,
                .desaturate = inverse,
                .parent_node_index = parent};
        };
        std::vector<glm::vec2> full(core::kMaxCropPolygonVertices);
        for (size_t i = 0; i < full.size(); ++i)
            full[i] = {std::cos(0.1f * static_cast<float>(i)), std::sin(0.1f * static_cast<float>(i))};

        lfs::rendering::ViewportRenderRequest request{};
        request.filters.crop_polygon_regions = {
            region({{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.5f, 2.0f}, {0.0f, 1.0f}}, true, 3),
            region({{0.0f, 0.0f}, {1.0f, 0.0f}}, false, 1), // Degenerate: skipped without a gap.
            region(full, false, 2),
        };
        auto params = ov::buildOverlayParamsCpuFloats(request, false, false, false, 0, false).value();
        ASSERT_EQ(params.size(), std::size_t{ov::TableParamCount} * 4u);
        const auto slot = [&](const std::size_t index) {
            return glm::vec4(params[index * 4], params[index * 4 + 1], params[index * 4 + 2], params[index * 4 + 3]);
        };

        const std::size_t first = ov::CropPolygonBase;
        EXPECT_EQ(slot(first), glm::vec4(1.0f, 1.0f, 1.0f, 3.0f));
        EXPECT_EQ(slot(first + ov::CropPolygonParams), glm::vec4(0.5f, 5.0f, 0.0f, 0.0f));
        for (int row = 0; row < 4; ++row)
            EXPECT_EQ(slot(first + ov::CropPolygonTransform + row),
                      glm::vec4(transform[0][row], transform[1][row], transform[2][row], transform[3][row]));
        EXPECT_EQ(slot(first + ov::CropPolygonVertices), glm::vec4(0.0f, 0.0f, 1.0f, 0.0f));
        EXPECT_EQ(slot(first + ov::CropPolygonVertices + 1), glm::vec4(1.0f, 1.0f, 0.5f, 2.0f));
        EXPECT_EQ(slot(first + ov::CropPolygonVertices + 2), glm::vec4(0.0f, 1.0f, 0.0f, 0.0f));

        const std::size_t second = first + ov::CropPolygonParamStride;
        EXPECT_EQ(slot(second), glm::vec4(1.0f, 0.0f, 0.0f, 2.0f));
        EXPECT_EQ(slot(second + ov::CropPolygonParams).y, static_cast<float>(core::kMaxCropPolygonVertices));
        EXPECT_EQ(slot(second + ov::CropPolygonParamStride - 1), glm::vec4(full[62], full[63]));
        EXPECT_EQ(slot(second + ov::CropPolygonParamStride), glm::vec4(0.0f));

        // More polygons than slots: the table keeps its size and the last slot holds the 16th.
        request.filters.crop_polygon_regions.assign(ov::CropPolygonCount + 4, region(full, false, 7));
        params = ov::buildOverlayParamsCpuFloats(request, false, false, false, 0, false).value();
        ASSERT_EQ(params.size(), std::size_t{ov::TableParamCount} * 4u);
        EXPECT_EQ(slot(first + (ov::CropPolygonCount - 1) * ov::CropPolygonParamStride).w, 7.0f);
    }

    TEST(VksplatOverlayParamsTest, RevealParametersArePackedForProjection) {
        namespace ov = detail;
        lfs::rendering::ViewportRenderRequest request{};
        request.reveal = lfs::rendering::GaussianRevealState{0.25f, 0.2f, 1.0f, 2.0f, 5.0f, 2, -3.0f, 6.0f};
        auto params = ov::buildOverlayParamsCpuFloats(request, false, false, false, 0, false).value();
        ASSERT_EQ(params.size(), std::size_t{ov::TableParamCount} * 4u);
        ov::appendVksplatRevealParams(params, request);
        ASSERT_EQ(params.size(), std::size_t{ov::VksplatTableParamCount} * 4u);
        EXPECT_FLOAT_EQ(params[ov::RevealParams * 4], 1.2f);
        EXPECT_FLOAT_EQ(params[ov::RevealParams * 4 + 1], -3.0f);
        EXPECT_FLOAT_EQ(params[ov::RevealParams * 4 + 2], 6.0f);
        EXPECT_FLOAT_EQ(params[ov::RevealParams * 4 + 3], 0.25f);
        EXPECT_FLOAT_EQ(params[ov::RevealEffectBounds * 4], 2.0f);
        EXPECT_FLOAT_EQ(params[ov::RevealEffectBounds * 4 + 1], 1.0f);
        EXPECT_FLOAT_EQ(params[ov::RevealEffectBounds * 4 + 2], 2.0f);
        EXPECT_FLOAT_EQ(params[ov::RevealEffectBounds * 4 + 3], 5.0f);
    }

    TEST_F(SceneManagerRenderStateTest, DeleteSelectedGaussiansRejectsSelectedCropVolumeWithoutRemovingIt) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, nullptr, parent_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        const auto cropbox_id = *cropbox_result;
        auto* cropbox_node = scene.getNodeById(cropbox_id);
        ASSERT_NE(cropbox_node, nullptr);
        const auto cropbox_name = cropbox_node->name;
        manager.selectNode(cropbox_name);

        const auto result = manager.deleteSelectedGaussiansWithHistory();

        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error(), "Use the Crop toolbar Delete action to remove selected crop volumes");
        EXPECT_NE(scene.getNodeById(cropbox_id), nullptr);
        EXPECT_EQ(manager.getSelectedNodeName(), cropbox_name);
    }

    TEST_F(SceneManagerRenderStateTest, SplatCropShapesFilterPointCloudRequestsInAllSelectionStates) {
        for (const auto shape : {core::NodeType::CROPBOX, core::NodeType::ELLIPSOID, core::NodeType::CROP_POLYGON}) {
            SCOPED_TRACE(static_cast<int>(shape));
            SceneManager manager;
            auto& scene = manager.getScene();
            const auto owner = scene.addSplat("Splat", makeTestSplat(0.0f));
            ASSERT_NE(owner, core::NULL_NODE);
            core::NodeId crop = core::NULL_NODE;
            if (shape == core::NodeType::CROPBOX) {
                crop = scene.addCropBox("Box", owner);
                scene.getCropBoxData(crop)->enabled = true;
            } else if (shape == core::NodeType::ELLIPSOID) {
                crop = scene.addEllipsoid("Ellipsoid", owner);
                scene.getEllipsoidData(crop)->enabled = true;
            } else {
                auto data = makeCropPolygonData();
                data.enabled = true;
                crop = scene.addCropPolygon("Polygon", owner, data);
            }
            ASSERT_NE(crop, core::NULL_NODE);
            ASSERT_EQ(scene.getNodeById(crop)->cropRole(), core::CropRole::Primary);
            Viewport viewport(640, 480);
            RenderSettings settings;
            settings.point_cloud_mode = true;
            const auto check = [&](const lfs::rendering::PointCloudRenderRequest& req) {
                EXPECT_EQ(req.filters.crop_box.has_value(), shape == core::NodeType::CROPBOX);
                EXPECT_EQ(req.filters.crop_ellipsoid.has_value(), shape == core::NodeType::ELLIPSOID);
                EXPECT_EQ(req.filters.crop_polygon.has_value(), shape == core::NodeType::CROP_POLYGON);
            };
            for (const bool selected : {true, false}) {
                SCOPED_TRACE(selected);
                if (selected)
                    manager.selectNode(crop);
                else
                    manager.clearSelection();
                const auto state = manager.buildRenderState();
                FrameContext ctx{.viewport = viewport, .scene_manager = &manager, .scene_state = state, .settings = settings, .render_size = {640, 480}};
                check(buildPointCloudRenderRequest(ctx, {640, 480}, state.model_transforms));
                check(buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(owner),
                                                       {640, 480}, state.model_transforms));
                if (selected) {
                    if (shape == core::NodeType::CROPBOX) {
                        ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
                        ctx.gizmo.cropbox_parent_node_index = state.cropboxes.front().parent_node_index;
                        ctx.gizmo.cropbox_min = {-3, -3, -3};
                        ctx.gizmo.cropbox_max = {3, 3, 3};
                    } else if (shape == core::NodeType::ELLIPSOID) {
                        ctx.gizmo.ellipsoid_active = ctx.gizmo.ellipsoid_affects_render = true;
                        ctx.gizmo.ellipsoid_parent_node_index = state.ellipsoids.front().parent_node_index;
                        ctx.gizmo.ellipsoid_radii = {3, 4, 5};
                    } else {
                        ctx.gizmo.crop_polygon_active = ctx.gizmo.crop_polygon_affects_render = true;
                        ctx.gizmo.crop_polygon_parent_node_index = state.crop_polygons.front().parent_node_index;
                        ctx.gizmo.crop_polygon_vertices = {{-2, -2}, {2, -2}, {0, 2}};
                        ctx.gizmo.crop_polygon_half_depth = 2;
                    }
                    const auto live = buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(owner),
                                                                       {640, 480}, state.model_transforms);
                    check(live);
                    if (shape == core::NodeType::CROPBOX && live.filters.crop_box)
                        EXPECT_EQ(live.filters.crop_box->min, glm::vec3(-3));
                    if (shape == core::NodeType::ELLIPSOID && live.filters.crop_ellipsoid)
                        EXPECT_EQ(live.filters.crop_ellipsoid->radii, (glm::vec3{3, 4, 5}));
                    if (shape == core::NodeType::CROP_POLYGON && live.filters.crop_polygon)
                        EXPECT_FLOAT_EQ(live.filters.crop_polygon->half_depth, 2);
                }
            }
        }
    }

    TEST_F(SceneManagerRenderStateTest, BoundTrainingRoiDoesNotFilterPointCloudDisplay) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto owner = scene.addSplat("Training", makeTestSplat(0.0f));
        scene.setTrainingModelNode(owner);
        const auto roi = scene.addCropBox("ROI", owner);
        ASSERT_NE(roi, core::NULL_NODE);
        scene.getCropBoxData(roi)->enabled = true;
        manager.selectNode(roi);
        const auto state = manager.buildRenderState();
        Viewport viewport(640, 480);
        RenderSettings settings;
        settings.point_cloud_mode = true;
        FrameContext ctx{.viewport = viewport, .scene_manager = &manager, .scene_state = state, .settings = settings, .render_size = {640, 480}};
        ctx.gizmo.cropbox_active = ctx.gizmo.cropbox_affects_render = true;
        ctx.gizmo.cropbox_parent_node_index = state.cropboxes.front().parent_node_index;
        EXPECT_FALSE(buildPointCloudRenderRequest(ctx, {640, 480}, state.model_transforms).filters.crop_box);
        EXPECT_FALSE(buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(owner),
                                                      {640, 480}, state.model_transforms)
                         .filters.crop_box);
    }

    TEST_F(SceneManagerRenderStateTest, PointCloudRoiNeverFiltersAndCropKeepsFilteringWhileRoiIsEdited) {
        for (const bool secondary_first : {false, true}) {
            SCOPED_TRACE(secondary_first);
            SceneManager manager;
            auto& scene = manager.getScene();
            // The ROI belongs to the dataset point cloud that training starts from.
            const auto cloud = scene.addPointCloud("Role Cloud", makeTestPointCloud(), scene.addDataset("Dataset"));
            ASSERT_NE(cloud, core::NULL_NODE);
            const auto make = [&](const core::CropRole role) {
                return cap::ensureCropBox(manager, nullptr, cloud, role);
            };
            const auto first = make(secondary_first ? core::CropRole::Secondary : core::CropRole::Primary);
            const auto second = make(secondary_first ? core::CropRole::Primary : core::CropRole::Secondary);
            ASSERT_TRUE(first);
            ASSERT_TRUE(second);
            const auto roi = secondary_first ? *second : *first;
            const auto crop = secondary_first ? *first : *second;
            scene.getNodeById(roi)->cropbox->min = {-2.0f, -2.0f, -2.0f};
            scene.getNodeById(roi)->cropbox->max = {2.0f, 2.0f, 2.0f};
            scene.getNodeById(crop)->cropbox->min = {-0.25f, -0.5f, -0.75f};
            scene.getNodeById(crop)->cropbox->max = {0.25f, 0.5f, 0.75f};
            Viewport viewport(640, 480);
            RenderSettings settings;
            manager.selectNode(roi);
            const auto scene_state = manager.buildRenderState();
            const FrameContext ctx{
                .viewport = viewport,
                .scene_manager = &manager,
                .scene_state = scene_state,
                .settings = settings,
                .render_size = {640, 480},
                .gizmo = {.cropbox_active = true,
                          .cropbox_min = {-3.0f, -3.0f, -3.0f},
                          .cropbox_max = {3.0f, 3.0f, 3.0f},
                          .cropbox_affects_render = true},
            };
            const auto req = buildPointCloudRenderRequest(ctx, {640, 480}, scene_state.model_transforms);
            ASSERT_TRUE(req.filters.crop_box);
            EXPECT_EQ(req.filters.crop_box->min, (glm::vec3{-0.25f, -0.5f, -0.75f}));
            EXPECT_EQ(req.filters.crop_box->max, (glm::vec3{0.25f, 0.5f, 0.75f}));
            const auto node_req = buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(cloud),
                                                                   {640, 480}, scene_state.model_transforms);
            ASSERT_TRUE(node_req.filters.crop_box);
            EXPECT_EQ(node_req.filters.crop_box->min, (glm::vec3{-0.25f, -0.5f, -0.75f}));
            scene.getNodeById(crop)->cropbox->enabled = false;
            scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);
            const auto roi_only_state = manager.buildRenderState();
            FrameContext roi_only = ctx;
            roi_only.scene_state = roi_only_state;
            const auto unfiltered = buildPointCloudRenderRequest(roi_only, {640, 480}, roi_only_state.model_transforms);
            EXPECT_FALSE(unfiltered.filters.crop_box);
            EXPECT_FALSE(unfiltered.filters.crop_ellipsoid);
            EXPECT_FALSE(unfiltered.filters.crop_polygon);
        }
    }
    TEST_F(SceneManagerRenderStateTest, PointCloudCropShapeRemainsActiveWhenRoiIsSelected) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto cloud = scene.addPointCloud("Shape Cloud", makeTestPointCloud(), scene.addDataset("Dataset"));
        ASSERT_NE(cloud, core::NULL_NODE);
        const auto roi = cap::ensureCropBox(manager, nullptr, cloud, core::CropRole::Primary);
        ASSERT_TRUE(roi);
        ASSERT_TRUE(cap::ensureCropBox(manager, nullptr, cloud, core::CropRole::Secondary));
        Viewport viewport(640, 480);
        RenderSettings settings;
        for (const auto shape : {core::NodeType::CROPBOX, core::NodeType::ELLIPSOID, core::NodeType::CROP_POLYGON}) {
            SCOPED_TRACE(static_cast<int>(shape));
            if (shape == core::NodeType::ELLIPSOID) {
                ASSERT_TRUE(cap::ensureEllipsoid(manager, nullptr, cloud, core::CropRole::Secondary));
            } else if (shape == core::NodeType::CROP_POLYGON) {
                auto data = makeCropPolygonData();
                data.role = core::CropRole::Secondary;
                ASSERT_TRUE(cap::createCropPolygon(manager, nullptr, cloud, data, glm::mat4(1.0f)));
            }
            ASSERT_NE(scene.getCropForRole(cloud, core::CropRole::Secondary, shape), core::NULL_NODE);
            ASSERT_EQ(scene.getCropForRole(cloud, core::CropRole::Primary, core::NodeType::CROPBOX), *roi);
            manager.selectNode(*roi);
            auto state = manager.buildRenderState();
            FrameContext ctx{.viewport = viewport, .scene_manager = &manager, .scene_state = state, .settings = settings, .render_size = {640, 480}};
            const auto req = buildPointCloudRenderRequest(ctx, {640, 480}, state.model_transforms);
            EXPECT_EQ(req.filters.crop_box.has_value(), shape == core::NodeType::CROPBOX);
            EXPECT_EQ(req.filters.crop_ellipsoid.has_value(), shape == core::NodeType::ELLIPSOID);
            EXPECT_EQ(req.filters.crop_polygon.has_value(), shape == core::NodeType::CROP_POLYGON);
            const auto node_req = buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(cloud),
                                                                   {640, 480}, state.model_transforms);
            EXPECT_EQ(node_req.filters.crop_box.has_value(), shape == core::NodeType::CROPBOX);
            EXPECT_EQ(node_req.filters.crop_ellipsoid.has_value(), shape == core::NodeType::ELLIPSOID);
            EXPECT_EQ(node_req.filters.crop_polygon.has_value(), shape == core::NodeType::CROP_POLYGON);
        }
    }
    TEST_F(SceneManagerRenderStateTest, PointCloudRequestKeepsSingleEnabledCropBoxAfterDeselection) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, nullptr, parent_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        auto* cropbox_node = scene.getNodeById(*cropbox_result);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_TRUE(cropbox_node->cropbox);
        cropbox_node->cropbox->enabled = true;
        cropbox_node->cropbox->inverse = true;
        cropbox_node->cropbox->min = {-1.0f, -2.0f, -3.0f};
        cropbox_node->cropbox->max = {1.0f, 2.0f, 3.0f};
        scene.setNodeTransform(cropbox_node->name, glm::translate(glm::mat4(1.0f), glm::vec3(2.0f, 3.0f, 4.0f)));
        scene.setNodeVisibility(*cropbox_result, false);
        manager.clearSelection();

        Viewport viewport(640, 480);
        auto scene_state = manager.buildRenderState();
        ASSERT_EQ(scene_state.cropboxes.size(), 1u);
        EXPECT_LT(scene_state.cropboxes.front().parent_node_index, 0);
        EXPECT_FALSE(scene_state.cropboxes.front().effectively_visible);
        EXPECT_TRUE(scene_state.cropboxes.front().parent_effectively_visible);
        RenderSettings settings;
        settings.desaturate_cropping = false;
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
        };
        const std::vector<glm::mat4> transforms = scene_state.model_transforms;

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        ASSERT_TRUE(request.filters.crop_box.has_value());
        EXPECT_FALSE(request.filters.crop_ellipsoid.has_value());
        EXPECT_EQ(request.filters.crop_box->min, glm::vec3(-1.0f, -2.0f, -3.0f));
        EXPECT_EQ(request.filters.crop_box->max, glm::vec3(1.0f, 2.0f, 3.0f));
        EXPECT_EQ(request.filters.crop_box->transform, glm::inverse(scene_state.cropboxes.front().world_transform));
        EXPECT_TRUE(request.filters.crop_inverse);
        EXPECT_FALSE(request.filters.crop_desaturate);
    }

    TEST_F(SceneManagerRenderStateTest, PointCloudRequestIgnoresHiddenSplatCropBoxFallback) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto hidden_splat_id = scene.addSplat("HiddenSplat", makeTestSplat(0.0f));
        ASSERT_NE(hidden_splat_id, lfs::core::NULL_NODE);
        const auto point_cloud_id = scene.addPointCloud("VisiblePoints", makeTestPointCloud());
        ASSERT_NE(point_cloud_id, lfs::core::NULL_NODE);

        auto cropbox_result = cap::ensureCropBox(manager, nullptr, hidden_splat_id);
        ASSERT_TRUE(cropbox_result) << cropbox_result.error();
        auto* cropbox_node = scene.getNodeById(*cropbox_result);
        ASSERT_NE(cropbox_node, nullptr);
        ASSERT_TRUE(cropbox_node->cropbox);
        cropbox_node->cropbox->enabled = true;
        scene.setNodeVisibility("HiddenSplat", false);
        manager.clearSelection();

        Viewport viewport(640, 480);
        auto scene_state = manager.buildRenderState();
        ASSERT_EQ(scene_state.cropboxes.size(), 1u);
        EXPECT_FALSE(scene_state.cropboxes.front().effectively_visible);
        EXPECT_FALSE(scene_state.cropboxes.front().parent_effectively_visible);
        RenderSettings settings;
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
        };
        const std::vector<glm::mat4> transforms = scene_state.model_transforms;

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        EXPECT_FALSE(request.filters.crop_box.has_value());
        EXPECT_FALSE(request.filters.crop_ellipsoid.has_value());
    }

    TEST_F(SceneManagerRenderStateTest, PointCloudRequestKeepsSingleEnabledEllipsoidAfterDeselection) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto parent_id = scene.addPointCloud("Model", makeTestPointCloud());
        ASSERT_NE(parent_id, lfs::core::NULL_NODE);

        auto ellipsoid_result = cap::ensureEllipsoid(manager, nullptr, parent_id);
        ASSERT_TRUE(ellipsoid_result) << ellipsoid_result.error();
        auto* ellipsoid_node = scene.getNodeById(*ellipsoid_result);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        ellipsoid_node->ellipsoid->enabled = true;
        ellipsoid_node->ellipsoid->inverse = true;
        ellipsoid_node->ellipsoid->radii = {2.0f, 3.0f, 4.0f};
        scene.setNodeTransform(ellipsoid_node->name, glm::translate(glm::mat4(1.0f), glm::vec3(3.0f, 4.0f, 5.0f)));
        scene.setNodeVisibility(*ellipsoid_result, false);
        manager.clearSelection();

        Viewport viewport(640, 480);
        auto scene_state = manager.buildRenderState();
        ASSERT_EQ(scene_state.ellipsoids.size(), 1u);
        EXPECT_LT(scene_state.ellipsoids.front().parent_node_index, 0);
        EXPECT_FALSE(scene_state.ellipsoids.front().effectively_visible);
        EXPECT_TRUE(scene_state.ellipsoids.front().parent_effectively_visible);
        RenderSettings settings;
        settings.desaturate_cropping = false;
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
        };
        const std::vector<glm::mat4> transforms = scene_state.model_transforms;

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        ASSERT_TRUE(request.filters.crop_ellipsoid.has_value());
        EXPECT_FALSE(request.filters.crop_box.has_value());
        EXPECT_EQ(request.filters.crop_ellipsoid->radii, glm::vec3(2.0f, 3.0f, 4.0f));
        EXPECT_EQ(request.filters.crop_ellipsoid->transform, glm::inverse(scene_state.ellipsoids.front().world_transform));
        EXPECT_TRUE(request.filters.crop_inverse);
        EXPECT_FALSE(request.filters.crop_desaturate);
    }

    TEST_F(SceneManagerRenderStateTest, PointCloudRequestIgnoresHiddenSplatEllipsoidFallback) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto hidden_splat_id = scene.addSplat("HiddenSplat", makeTestSplat(0.0f));
        ASSERT_NE(hidden_splat_id, lfs::core::NULL_NODE);
        const auto point_cloud_id = scene.addPointCloud("VisiblePoints", makeTestPointCloud());
        ASSERT_NE(point_cloud_id, lfs::core::NULL_NODE);

        auto ellipsoid_result = cap::ensureEllipsoid(manager, nullptr, hidden_splat_id);
        ASSERT_TRUE(ellipsoid_result) << ellipsoid_result.error();
        auto* ellipsoid_node = scene.getNodeById(*ellipsoid_result);
        ASSERT_NE(ellipsoid_node, nullptr);
        ASSERT_TRUE(ellipsoid_node->ellipsoid);
        ellipsoid_node->ellipsoid->enabled = true;
        scene.setNodeVisibility("HiddenSplat", false);
        manager.clearSelection();

        Viewport viewport(640, 480);
        auto scene_state = manager.buildRenderState();
        ASSERT_EQ(scene_state.ellipsoids.size(), 1u);
        EXPECT_FALSE(scene_state.ellipsoids.front().effectively_visible);
        EXPECT_FALSE(scene_state.ellipsoids.front().parent_effectively_visible);
        RenderSettings settings;
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
        };
        const std::vector<glm::mat4> transforms = scene_state.model_transforms;

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        EXPECT_FALSE(request.filters.crop_box.has_value());
        EXPECT_FALSE(request.filters.crop_ellipsoid.has_value());
    }

    TEST(ViewportRequestBuilderTest, PointCloudRequestUsesCropBoxWhenBothPointCloudGizmosAffectRender) {
        Viewport viewport(640, 480);
        SceneRenderState scene_state;
        RenderSettings settings;
        settings.desaturate_cropping = false;
        const auto ellipsoid_transform = glm::translate(glm::mat4(1.0f), glm::vec3(4.0f, 5.0f, 6.0f));
        const FrameContext ctx{
            .viewport = viewport,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
            .gizmo =
                {.cropbox_active = true,
                 .cropbox_min = {-1.0f, -1.0f, -1.0f},
                 .cropbox_max = {1.0f, 1.0f, 1.0f},
                 .cropbox_transform = glm::mat4(1.0f),
                 .cropbox_affects_render = true,
                 .cropbox_parent_node_index = 0,
                 .ellipsoid_active = true,
                 .ellipsoid_radii = {3.0f, 4.0f, 5.0f},
                 .ellipsoid_transform = ellipsoid_transform,
                 .ellipsoid_affects_render = true,
                 .ellipsoid_parent_node_index = 0},
        };
        const std::vector<glm::mat4> transforms{glm::mat4(1.0f)};

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        ASSERT_TRUE(request.filters.crop_box.has_value());
        EXPECT_FALSE(request.filters.crop_ellipsoid.has_value());
        EXPECT_EQ(request.filters.crop_box->min, glm::vec3(-1.0f, -1.0f, -1.0f));
        EXPECT_EQ(request.filters.crop_box->max, glm::vec3(1.0f, 1.0f, 1.0f));
        EXPECT_EQ(request.filters.crop_box->transform, glm::mat4(1.0f));
        EXPECT_FALSE(request.filters.crop_inverse);
        EXPECT_FALSE(request.filters.crop_desaturate);
    }

    TEST(ViewportRequestBuilderTest, MeshHeadlightDirectionIsBoundToEachViewCamera) {
        SceneRenderState scene_state;
        lfs::core::MeshData mesh;
        scene_state.meshes.push_back({
            .mesh = &mesh,
            .transform = glm::mat4(1.0f),
        });
        const RenderSettings settings{};

        const auto left_items = buildViewportMeshDrawItems(scene_state, settings, {1.0f, 0.0f, 0.0f});
        const auto right_items = buildViewportMeshDrawItems(scene_state, settings, {0.0f, 0.0f, -1.0f});

        ASSERT_EQ(left_items.size(), 1u);
        ASSERT_EQ(right_items.size(), 1u);
        EXPECT_TRUE(left_items.front().camera_relative_light);
        EXPECT_TRUE(right_items.front().camera_relative_light);
        EXPECT_EQ(left_items.front().light_dir, glm::vec3(1.0f, 0.0f, 0.0f));
        EXPECT_EQ(right_items.front().light_dir, glm::vec3(0.0f, 0.0f, -1.0f));
        EXPECT_NE(left_items.front().light_dir, right_items.front().light_dir);
    }

    TEST(ViewportRequestBuilderTest, PointCloudRequestKeepsActiveCropBoxBehavior) {
        Viewport viewport(640, 480);
        SceneRenderState scene_state;
        RenderSettings settings;
        settings.desaturate_cropping = true;
        const auto cropbox_transform = glm::translate(glm::mat4(1.0f), glm::vec3(1.0f, 0.0f, 0.0f));
        const FrameContext ctx{
            .viewport = viewport,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
            .gizmo =
                {.cropbox_active = true,
                 .cropbox_min = {-2.0f, -3.0f, -4.0f},
                 .cropbox_max = {2.0f, 3.0f, 4.0f},
                 .cropbox_transform = cropbox_transform,
                 .cropbox_affects_render = true,
                 .cropbox_parent_node_index = -1},
        };
        const std::vector<glm::mat4> transforms{glm::mat4(1.0f)};

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        ASSERT_TRUE(request.filters.crop_box.has_value());
        EXPECT_FALSE(request.filters.crop_ellipsoid.has_value());
        EXPECT_EQ(request.filters.crop_box->min, glm::vec3(-2.0f, -3.0f, -4.0f));
        EXPECT_EQ(request.filters.crop_box->max, glm::vec3(2.0f, 3.0f, 4.0f));
        EXPECT_EQ(request.filters.crop_box->transform, glm::inverse(cropbox_transform));
        EXPECT_FALSE(request.filters.crop_inverse);
        EXPECT_TRUE(request.filters.crop_desaturate);
    }

    TEST(ViewportRequestBuilderTest, PointCloudRequestCarriesSelectionOverlay) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        Viewport viewport(640, 480);
        SceneRenderState scene_state;
        scene_state.selection_mask = std::make_shared<Tensor>(
            Tensor::zeros({size_t{2}}, Device::CPU, DataType::UInt8));
        scene_state.selection_mask->ptr<std::uint8_t>()[0] = 1;

        Tensor preview_selection =
            Tensor::zeros({size_t{2}}, Device::CPU, DataType::UInt8);
        preview_selection.ptr<std::uint8_t>()[1] = 1;

        RenderSettings settings;
        settings.selection_color_preview = {0.1f, 0.9f, 0.2f};
        settings.voxel_size = 0.02f;

        const FrameContext ctx{
            .viewport = viewport,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
            .viewport_pos = {0, 0},
            .cursor_preview =
                {.add_mode = false,
                 .preview_selection = &preview_selection},
        };
        const std::vector<glm::mat4> transforms{glm::mat4(1.0f)};

        const auto request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);

        EXPECT_EQ(request.overlay.selection_mask, scene_state.selection_mask);
        EXPECT_EQ(request.overlay.transient_mask.mask, &preview_selection);
        EXPECT_FALSE(request.overlay.transient_mask.additive);
        EXPECT_EQ(request.overlay.selection_colors[1], lfs::rendering::defaultSelectionColorTable()[1]);
        EXPECT_EQ(request.overlay.selection_colors[lfs::rendering::kSelectionPreviewColorIndex],
                  glm::vec4(settings.selection_color_preview, 1.0f));
        EXPECT_EQ(request.render.voxel_size, settings.voxel_size);
    }

    // Catches a preview timer that never reports the next refresh (the idle loop
    // then refreshes only on unrelated redraws), reports it as due right away
    // (the loop spins), or leaves the last training state unshown after a pause.
    TEST(ViewportFrameLifecycleServiceTest, TrainingRefreshRunsOnItsOwnIntervalAndOnceAfterStopping) {
        ViewportFrameLifecycleService service;
        constexpr float interval = 0.05f;
        EXPECT_EQ(service.handleTrainingRefresh(true, interval), DirtyFlag::SPLATS);
        EXPECT_EQ(service.handleTrainingRefresh(true, interval), 0u);
        const double wait = service.secondsUntilTrainingRefresh(interval);
        EXPECT_GT(wait, 0.0);
        EXPECT_LE(wait, static_cast<double>(interval));
        std::this_thread::sleep_for(std::chrono::duration<double>(wait + 0.005));
        EXPECT_EQ(service.secondsUntilTrainingRefresh(interval), 0.0);
        EXPECT_EQ(service.handleTrainingRefresh(true, interval), DirtyFlag::SPLATS);

        EXPECT_EQ(service.handleTrainingRefresh(false, interval), DirtyFlag::SPLATS);
        EXPECT_EQ(service.handleTrainingRefresh(false, interval), 0u);
    }

    TEST(ViewportFrameLifecycleServiceTest, RestRenderRestartsTheIdlePreviewBudget) {
        ViewportFrameLifecycleService service;
        constexpr float interval = 0.05f;
        EXPECT_EQ(service.handleTrainingRefresh(true, interval), DirtyFlag::SPLATS);
        // Motion deferred the requested preview until the camera came to rest.
        std::this_thread::sleep_for(std::chrono::milliseconds(60));
        service.restartTrainingRefresh();
        EXPECT_EQ(service.handleTrainingRefresh(true, interval), 0u);
        EXPECT_GT(service.secondsUntilTrainingRefresh(interval), 0.0);
        // A pause still publishes the final training state immediately.
        EXPECT_EQ(service.handleTrainingRefresh(false, interval), DirtyFlag::SPLATS);
    }

    TEST(ViewportFrameLifecycleServiceTest, ResizeActiveDefersFullRefreshUntilDebounceCompletes) {
        ViewportFrameLifecycleService service;

        const auto initial_resize = service.handleViewportResize({640, 480});
        EXPECT_EQ(initial_resize.dirty, DirtyFlag::VIEWPORT | DirtyFlag::CAMERA | DirtyFlag::OVERLAY);
        EXPECT_FALSE(initial_resize.completed);

        EXPECT_EQ(service.setViewportResizeActive(true), 0u);

        const auto active_resize = service.handleViewportResize({800, 600});
        EXPECT_EQ(active_resize.dirty, DirtyFlag::OVERLAY);
        EXPECT_FALSE(active_resize.completed);
        EXPECT_TRUE(active_resize.render_resized_frame);
        EXPECT_TRUE(active_resize.use_interactive_render_scale);
        EXPECT_FALSE(active_resize.require_immediate_output_resize);
        EXPECT_TRUE(service.isResizeDeferring());

        EXPECT_EQ(service.setViewportResizeActive(false),
                  DirtyFlag::VIEWPORT | DirtyFlag::CAMERA | DirtyFlag::OVERLAY);

        const auto debounce_step_1 = service.handleViewportResize({800, 600});
        EXPECT_EQ(debounce_step_1.dirty, DirtyFlag::OVERLAY);
        EXPECT_FALSE(debounce_step_1.completed);

        const auto debounce_step_2 = service.handleViewportResize({800, 600});
        EXPECT_EQ(debounce_step_2.dirty, DirtyFlag::OVERLAY);
        EXPECT_FALSE(debounce_step_2.completed);

        waitUntilResizeSettleReady(service);
        const auto debounce_step_3 = service.handleViewportResize({800, 600});
        EXPECT_EQ(debounce_step_3.dirty, DirtyFlag::VIEWPORT | DirtyFlag::CAMERA);
        EXPECT_TRUE(debounce_step_3.completed);
        EXPECT_FALSE(service.isResizeDeferring());
    }

    TEST(ViewportFrameLifecycleServiceTest, PassiveWindowResizeDefersFullRefreshUntilDebounceCompletes) {
        ViewportFrameLifecycleService service;

        EXPECT_EQ(service.handleViewportResize({640, 480}).dirty,
                  DirtyFlag::VIEWPORT | DirtyFlag::CAMERA | DirtyFlag::OVERLAY);

        const auto passive_resize = service.handleViewportResize({800, 600});
        EXPECT_EQ(passive_resize.dirty, DirtyFlag::OVERLAY);
        EXPECT_FALSE(passive_resize.completed);
        EXPECT_TRUE(passive_resize.render_resized_frame);
        EXPECT_TRUE(passive_resize.use_interactive_render_scale);
        EXPECT_FALSE(passive_resize.require_immediate_output_resize);
        EXPECT_TRUE(service.isResizeDeferring());

        EXPECT_EQ(service.handleViewportResize({800, 600}).dirty, DirtyFlag::OVERLAY);
        EXPECT_EQ(service.handleViewportResize({800, 600}).dirty, DirtyFlag::OVERLAY);

        waitUntilResizeSettleReady(service);
        const auto completed = service.handleViewportResize({800, 600});
        EXPECT_EQ(completed.dirty, DirtyFlag::VIEWPORT | DirtyFlag::CAMERA);
        EXPECT_TRUE(completed.completed);
        EXPECT_FALSE(service.isResizeDeferring());
    }

    TEST(ViewportFrameLifecycleServiceTest, DiscreteLayoutResizeRendersAtFullResolution) {
        ViewportFrameLifecycleService service;

        EXPECT_EQ(service.handleViewportResize({640, 480}).dirty,
                  DirtyFlag::VIEWPORT | DirtyFlag::CAMERA | DirtyFlag::OVERLAY);
        EXPECT_EQ(service.setViewportResizeActive(
                      true, ViewportResizeRenderPolicy::FullResolution),
                  0u);

        const auto layout_resize = service.handleViewportResize({960, 480});
        EXPECT_EQ(layout_resize.dirty, DirtyFlag::OVERLAY);
        EXPECT_TRUE(layout_resize.render_resized_frame);
        EXPECT_FALSE(layout_resize.use_interactive_render_scale);
        EXPECT_TRUE(layout_resize.require_immediate_output_resize);
        EXPECT_TRUE(service.isResizeDeferring());

        const auto guarded_frame = service.handleViewportResize({960, 480});
        EXPECT_FALSE(guarded_frame.render_resized_frame);
        EXPECT_TRUE(guarded_frame.require_immediate_output_resize);

        EXPECT_EQ(service.setViewportResizeActive(false),
                  DirtyFlag::VIEWPORT | DirtyFlag::CAMERA | DirtyFlag::OVERLAY);
    }

    TEST(ViewportFrameLifecycleServiceTest, ExplicitRefreshDeferralCompletesAfterStableFrames) {
        ViewportFrameLifecycleService service;

        EXPECT_EQ(service.handleViewportResize({640, 480}).dirty,
                  DirtyFlag::VIEWPORT | DirtyFlag::CAMERA | DirtyFlag::OVERLAY);
        EXPECT_EQ(service.deferViewportRefresh(), DirtyFlag::OVERLAY);
        EXPECT_TRUE(service.isResizeDeferring());

        EXPECT_EQ(service.handleViewportResize({640, 480}).dirty, DirtyFlag::OVERLAY);
        EXPECT_EQ(service.handleViewportResize({640, 480}).dirty, DirtyFlag::OVERLAY);

        waitUntilResizeSettleReady(service);
        const auto completed = service.handleViewportResize({640, 480});
        EXPECT_EQ(completed.dirty, DirtyFlag::VIEWPORT | DirtyFlag::CAMERA);
        EXPECT_TRUE(completed.completed);
        EXPECT_FALSE(service.isResizeDeferring());
    }

    TEST(ViewportFrameLifecycleServiceTest, ModelChangeClearsCachedViewportArtifactsOncePerModelPointer) {
        ViewportFrameLifecycleService service;
        ViewportArtifactService artifacts;

        const auto generation_before = artifacts.artifactGeneration();
        const auto first_change = service.handleModelChange(0x1234, artifacts);
        EXPECT_TRUE(first_change.changed);
        EXPECT_EQ(first_change.previous_model_ptr, 0u);
        EXPECT_GT(artifacts.artifactGeneration(), generation_before);

        const auto generation_after_first_change = artifacts.artifactGeneration();
        const auto repeated_change = service.handleModelChange(0x1234, artifacts);
        EXPECT_FALSE(repeated_change.changed);
        EXPECT_EQ(artifacts.artifactGeneration(), generation_after_first_change);
    }

    TEST(ViewportFrameLifecycleServiceTest, ModelSourceChangesInvalidateOnceInBothDirections) {
        using Source = ViewportFrameLifecycleService::ModelSource;
        ViewportFrameLifecycleService service;
        ViewportArtifactService artifacts;

        EXPECT_TRUE(service.handleModelChange(0x1234, artifacts, Source::Scene).changed);
        auto generation = artifacts.artifactGeneration();
        EXPECT_TRUE(service.handleModelChange(0x1234, artifacts, Source::Training).changed);
        EXPECT_GT(artifacts.artifactGeneration(), generation);
        generation = artifacts.artifactGeneration();
        EXPECT_FALSE(service.handleModelChange(0x1234, artifacts, Source::Training).changed);
        EXPECT_EQ(artifacts.artifactGeneration(), generation);
        EXPECT_TRUE(service.handleModelChange(0x1234, artifacts, Source::Scene).changed);
        EXPECT_GT(artifacts.artifactGeneration(), generation);
        generation = artifacts.artifactGeneration();
        EXPECT_FALSE(service.handleModelChange(0x1234, artifacts, Source::Scene).changed);
        EXPECT_EQ(artifacts.artifactGeneration(), generation);

        service.resetModelTracking();
        EXPECT_TRUE(service.handleModelChange(0x1234, artifacts, Source::Training).changed);
    }

    enum class DepthStorage { CPU,
                              CUDA,
                              Vulkan };
    class ViewportDepthBackendTest : public ::testing::TestWithParam<DepthStorage> {};

    TEST_P(ViewportDepthBackendTest, SamplesStridedDepthOnTheStorageBackend) {
        const bool on_cpu = GetParam() == DepthStorage::CPU;
        const auto backend = GetParam() == DepthStorage::Vulkan ? core::GpuBackend::Vulkan
                                                                : core::GpuBackend::CUDA;
        if (!on_cpu && !core::gpu_backend_available(backend)) {
            GTEST_SKIP() << "Requested GPU backend unavailable";
        }
        core::GpuBackendScope scope(backend);
        auto depth = core::Tensor::from_vector(
            {99.0f, 2.0f, 3.0f, 99.0f, 99.0f, 4.0f, 5.0f, 99.0f},
            {1, 2, 4}, core::Device::CPU);
        if (!on_cpu) {
            depth = depth.gpu();
        }
        depth = depth.slice(2, 1, 3);
        ASSERT_FALSE(depth.is_contiguous());
        const auto original_backend = core::gpu_backend_of(depth);

        lfs::rendering::FrameMetadata metadata{};
        metadata.valid = true;
        metadata.depth_panel_count = 1;
        metadata.depth_panels[0].depth = std::make_shared<core::Tensor>(std::move(depth));
        metadata.depth_panels[0].pixel_geometry = {
            .storage_size = {2, 2},
            .full_raster_size = {2, 2},
            .storage_origin = {0, 0},
        };
        ViewportArtifactService artifacts;
        artifacts.updateFromImageOutput({}, metadata, {4, 4}, true);

        // The selected default is independent of the storage being sampled.
        core::GpuBackendScope other(backend == core::GpuBackend::CUDA ? core::GpuBackend::Vulkan
                                                                      : core::GpuBackend::CUDA);
        EXPECT_FLOAT_EQ(artifacts.sampleLinearDepth({0, 0}, {4, 4}).view_depth, 2.0f);
        EXPECT_FLOAT_EQ(artifacts.sampleLinearDepth({3, 0}, {4, 4}).view_depth, 3.0f);
        EXPECT_FLOAT_EQ(artifacts.sampleLinearDepth({0, 3}, {4, 4}).view_depth, 4.0f);
        EXPECT_FLOAT_EQ(artifacts.sampleLinearDepth({3, 3}, {4, 4}).view_depth, 5.0f);
        EXPECT_EQ(core::gpu_backend_of(*metadata.depth_panels[0].depth), original_backend);
    }

    INSTANTIATE_TEST_SUITE_P(StorageBackends, ViewportDepthBackendTest,
                             ::testing::Values(DepthStorage::CPU, DepthStorage::CUDA, DepthStorage::Vulkan));

    TEST(ViewportArtifactServiceTest, ExplicitSplitPanelSamplingUsesPanelLocalCoordinates) {
        ViewportArtifactService artifacts;

        auto left_depth = lfs::core::Tensor::from_vector(
                              std::vector<float>(512, 1.0f),
                              {size_t{1}, size_t{1}, size_t{512}},
                              lfs::core::Device::CPU)
                              .gpu();
        auto right_values = std::vector<float>(512, 2.0f);
        right_values[256] = 42.0f;
        auto right_depth = lfs::core::Tensor::from_vector(
                               right_values,
                               {size_t{1}, size_t{1}, size_t{512}},
                               lfs::core::Device::CPU)
                               .gpu();

        const lfs::rendering::FrameMetadata metadata{
            .depth_panels =
                {lfs::rendering::FramePanelMetadata{
                     .depth = std::make_shared<lfs::core::Tensor>(std::move(left_depth)),
                     .start_position = 0.0f,
                     .end_position = 0.5f,
                     .pixel_geometry = {
                         .storage_size = {512, 1},
                         .full_raster_size = {512, 1},
                         .storage_origin = {0, 0},
                     },
                 },
                 lfs::rendering::FramePanelMetadata{
                     .depth = std::make_shared<lfs::core::Tensor>(std::move(right_depth)),
                     .start_position = 0.5f,
                     .end_position = 1.0f,
                     .pixel_geometry = {
                         .storage_size = {512, 1},
                         .full_raster_size = {512, 1},
                         .storage_origin = {0, 0},
                     },
                 }},
            .depth_panel_count = 2,
            .valid = true,
            .depth_is_ndc = false,
        };
        artifacts.updateFromImageOutput({}, metadata, {1024, 1}, false);

        const auto depth = artifacts.sampleLinearDepth(
            {256, 0}, {512, 1}, SplitViewPanelId::Right);
        ASSERT_TRUE(depth.hit());
        EXPECT_FLOAT_EQ(depth.view_depth, 42.0f);
    }

    TEST(ViewportFrameLifecycleServiceTest, MissingViewportOutputForcesFreshRedraw) {
        ViewportFrameLifecycleService service;

        EXPECT_EQ(
            service.requiredDirtyMask(false, true, SplitViewMode::Disabled),
            DirtyFlag::ALL);
        EXPECT_EQ(
            service.requiredDirtyMask(false, false, SplitViewMode::NodeComparison),
            DirtyFlag::ALL | DirtyFlag::SPLIT_VIEW);
        EXPECT_EQ(
            service.requiredDirtyMask(true, true, SplitViewMode::NodeComparison),
            0u);
    }

    TEST(ViewportRequestBuilderTest, CursorPreviewTargetsOnlyItsSplitPanel) {
        Viewport viewport;
        RenderSettings settings;
        FrameContext ctx{
            .viewport = viewport,
            .settings = settings,
            .render_size = {800, 600},
            .cursor_preview =
                {.active = true,
                 .x = 120.0f,
                 .y = 80.0f,
                 .radius = 24.0f,
                 .add_mode = true,
                 .panel = SplitViewPanelId::Right},
        };

        const auto left_request = buildViewportRenderRequest(
            ctx, {400, 600}, &ctx.viewport, SplitViewPanelId::Left);
        const auto right_request = buildViewportRenderRequest(
            ctx, {400, 600}, &ctx.viewport, SplitViewPanelId::Right);

        EXPECT_FALSE(left_request.overlay.cursor.enabled);
        EXPECT_TRUE(right_request.overlay.cursor.enabled);
    }

    // Catches the passive brush hover tinting splats: it never re-renders on motion, so
    // the first unrelated frame froze a green brush blob where the pointer last rested.
    TEST(ViewportRequestBuilderTest, CursorPreviewWithoutSplatHighlightLeavesSplatsUntinted) {
        Viewport viewport;
        RenderSettings settings;
        FrameContext ctx{
            .viewport = viewport,
            .settings = settings,
            .render_size = {800, 600},
            .cursor_preview =
                {.active = true,
                 .x = 120.0f,
                 .y = 80.0f,
                 .radius = 24.0f,
                 .add_mode = true,
                 .highlight_splats = false},
        };

        EXPECT_FALSE(buildViewportRenderRequest(ctx, {800, 600}).overlay.cursor.enabled);
        ctx.cursor_preview.highlight_splats = true;
        EXPECT_TRUE(buildViewportRenderRequest(ctx, {800, 600}).overlay.cursor.enabled);
    }

    TEST(ViewportRequestBuilderTest, TrainingSuppressesInteractiveSelectionOverlayButKeepsRenderMarkers) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        Viewport viewport(640, 480);
        SceneRenderState scene_state;
        scene_state.selection_mask = std::make_shared<Tensor>(
            Tensor::zeros({size_t{2}}, Device::CPU, DataType::UInt8));
        scene_state.selected_node_mask = {true, false};

        Tensor preview_selection =
            Tensor::zeros({size_t{2}}, Device::CPU, DataType::UInt8);

        RenderSettings settings;
        settings.show_rings = true;
        settings.show_center_markers = true;
        settings.desaturate_unselected = true;
        settings.selection_color_center_marker = glm::vec3(0.25f, 0.5f, 0.75f);

        const FrameContext ctx{
            .viewport = viewport,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
            .viewport_pos = {0, 0},
            .training_active = true,
            .cursor_preview =
                {.active = true,
                 .x = 120.0f,
                 .y = 80.0f,
                 .radius = 24.0f,
                 .add_mode = true,
                 .preview_selection = &preview_selection,
                 .focused_gaussian_id = 1,
                 .selection_mode = SelectionPreviewMode::Rings},
        };

        const auto request = buildViewportRenderRequest(ctx, {640, 480});

        EXPECT_TRUE(request.overlay.markers.show_rings);
        EXPECT_TRUE(request.overlay.markers.show_center_markers);
        EXPECT_EQ(request.overlay.selection_colors[0], glm::vec4(settings.selection_color_center_marker, 1.0f));
        EXPECT_FALSE(request.overlay.cursor.enabled);
        EXPECT_EQ(request.overlay.emphasis.mask, nullptr);
        EXPECT_EQ(request.overlay.emphasis.transient_mask.mask, nullptr);
        EXPECT_FALSE(request.overlay.emphasis.transient_mask.additive);
        EXPECT_TRUE(request.overlay.emphasis.emphasized_node_mask.empty());
        EXPECT_FALSE(request.overlay.emphasis.dim_non_emphasized);
        EXPECT_EQ(request.overlay.emphasis.focused_gaussian_id, -1);

        const std::vector<glm::mat4> transforms{glm::mat4(1.0f)};
        const auto point_cloud_request = buildPointCloudRenderRequest(ctx, {640, 480}, transforms);
        EXPECT_EQ(point_cloud_request.overlay.selection_mask, nullptr);
        EXPECT_EQ(point_cloud_request.overlay.transient_mask.mask, nullptr);
    }

    // Gating the whole selection overlay instead of only the Gaussian mask would drop node emphasis too.
    TEST(ViewportRequestBuilderTest, HiddenGaussianSelectionKeepsNodeEmphasis) {
        using lfs::core::DataType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        Viewport viewport(640, 480);
        SceneRenderState scene_state;
        scene_state.selection_mask = std::make_shared<Tensor>(
            Tensor::zeros({size_t{2}}, Device::CPU, DataType::UInt8));
        scene_state.selection_mask->ptr<std::uint8_t>()[0] = 1;
        scene_state.has_selection = true;
        scene_state.selected_node_mask = {true, false};

        RenderSettings settings;
        settings.desaturate_unselected = true;

        FrameContext ctx{
            .viewport = viewport,
            .scene_state = scene_state,
            .settings = settings,
            .render_size = {640, 480},
            .viewport_pos = {0, 0},
        };
        const std::vector<glm::mat4> transforms{glm::mat4(1.0f)};

        const auto shown = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_EQ(shown.overlay.emphasis.mask, scene_state.selection_mask);
        EXPECT_TRUE(shown.overlay.has_selection);
        EXPECT_EQ(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).overlay.selection_mask,
                  scene_state.selection_mask);

        ctx.gaussian_selection_visible = false;
        const auto hidden = buildViewportRenderRequest(ctx, {640, 480});
        EXPECT_EQ(hidden.overlay.emphasis.mask, nullptr);
        EXPECT_FALSE(hidden.overlay.has_selection);
        EXPECT_EQ(hidden.overlay.emphasis.emphasized_node_mask, scene_state.selected_node_mask);
        EXPECT_TRUE(hidden.overlay.emphasis.dim_non_emphasized);
        EXPECT_EQ(buildPointCloudRenderRequest(ctx, {640, 480}, transforms).overlay.selection_mask, nullptr);
    }

    TEST_F(RenderingManagerEventsTest, NodeSelectionRequestsOneRedrawWithoutAnimation) {
        SceneManager scene_manager;
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        services().set(&scene_manager);
        services().set(&manager);
        auto& scene = scene_manager.getScene();
        const auto left = scene.addSplat("left", makeTestSplat(0.0f));
        const auto right = scene.addSplat("right", makeTestSplat(1.0f));
        auto& ledger = manager.frameDemandLedger();
        ledger.setVisibleViews(1);
        (void)ledger.plan(FrameClock::now());

        const auto expect_one_redraw = [&](const size_t selected_count) {
            EXPECT_EQ(scene_manager.getSelectedNodeNames().size(), selected_count);
            const auto plan = ledger.plan(FrameClock::now());
            EXPECT_TRUE(plan.present);
            EXPECT_NE(plan.view_flags[0] & DirtyFlag::SELECTION, 0u);
            // Consume the selection change, then poll inside the former animation interval.
            // A persistent tint needs one redraw; a timer would keep requesting more.
            for (int i = 0; i < 3; ++i) {
                (void)manager.pollDirtyState();
                EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());
                EXPECT_FALSE(ledger.nextDeadline(FrameClock::now()).has_value());
            }
        };

        scene_manager.selectNode(left);
        expect_one_redraw(1);
        scene_manager.selectNode(left);
        EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());
        scene_manager.addToSelection(right);
        expect_one_redraw(2);
        scene_manager.removeFromSelection(left);
        expect_one_redraw(1);
        scene_manager.selectNodesById({left, right});
        expect_one_redraw(2);
        scene_manager.clearSelection();
        expect_one_redraw(0);
    }

    TEST_F(RenderingManagerEventsTest, SceneReconstructionReadinessRequestsOneFollowupFrame) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        manager.retainVisibleViews({manager_views.activeView()});
        auto settings = manager.getSettings();
        settings.scene_upscaler = "spatial";
        settings.scene_upscaler_preset = "balanced";
        manager.updateSettings(settings);
        auto& ledger = manager.frameDemandLedger();
        // The settings frame rendered before presentation prepared reconstruction.
        (void)ledger.plan(FrameClock::now());

        const auto ready = resolveSceneUpscalerSelection(SceneUpscalerBackend::Spatial, true);
        manager.reportSceneUpscalerRuntimeSelection(manager_views.activeView(), ready);
        EXPECT_EQ(manager.sceneUpscalerRuntimeSelection(), ready);
        const auto plan = ledger.plan(FrameClock::now());
        EXPECT_TRUE(plan.present);
        EXPECT_NE(plan.view_flags[0] & DirtyFlag::TEMPORAL, 0u);
        EXPECT_FLOAT_EQ(manager.getSettings().scene_upscaler_scale, 0.67f);

        for (int i = 0; i < 3; ++i) {
            manager.reportSceneUpscalerRuntimeSelection(manager_views.activeView(), ready);
            EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());
            EXPECT_FALSE(ledger.nextDeadline(FrameClock::now()).has_value());
        }
    }

    TEST_F(RenderingManagerEventsTest, SceneReconstructionFallbackAndRecoveryRequestFrames) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        manager.retainVisibleViews({manager_views.activeView()});
        auto& ledger = manager.frameDemandLedger();
        (void)ledger.plan(FrameClock::now());
        const auto ready = resolveSceneUpscalerSelection(SceneUpscalerBackend::Spatial, true);
        const auto fallback = resolveSceneUpscalerSelection(SceneUpscalerBackend::Spatial, false);
        const auto native = resolveSceneUpscalerSelection(SceneUpscalerBackend::Native, true);
        for (const auto selection : {ready, fallback, ready, native}) {
            manager.reportSceneUpscalerRuntimeSelection(manager_views.activeView(), selection);
            EXPECT_EQ(manager.sceneUpscalerRuntimeSelection(), selection);
            const auto plan = ledger.plan(FrameClock::now());
            EXPECT_TRUE(plan.present);
            EXPECT_NE(plan.view_flags[0] & DirtyFlag::TEMPORAL, 0u);
            manager.reportSceneUpscalerRuntimeSelection(manager_views.activeView(), selection);
            EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());
        }
    }

    TEST_F(RenderingManagerEventsTest, SceneReconstructionUnchangedFeedbackPreservesIdleAndPresetUpdates) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        manager.retainVisibleViews({manager_views.activeView()});
        auto& ledger = manager.frameDemandLedger();
        (void)ledger.plan(FrameClock::now());
        manager.reportSceneUpscalerRuntimeSelection(manager_views.activeView(), {});
        EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());

        const auto ready = resolveSceneUpscalerSelection(SceneUpscalerBackend::Spatial, true);
        manager.reportSceneUpscalerRuntimeSelection(manager_views.activeView(), ready);
        (void)ledger.plan(FrameClock::now());
        for (const auto& preset : sceneUpscalerDescriptor(SceneUpscalerBackend::Spatial).presets) {
            auto settings = manager.getSettings();
            settings.scene_upscaler = "spatial";
            settings.scene_upscaler_preset = preset.id;
            manager.updateSettings(settings);
            EXPECT_TRUE(ledger.plan(FrameClock::now()).present);
            EXPECT_FLOAT_EQ(manager.getSettings().scene_upscaler_scale, preset.input_scale);
            manager.reportSceneUpscalerRuntimeSelection(manager_views.activeView(), ready);
            EXPECT_TRUE(ledger.plan(FrameClock::now()).empty());
        }
    }

    TEST(RenderAnimationStateTest, PivotAndExplicitOverlayAnimationsStillRequestFrames) {
        RenderAnimationState state;
        EXPECT_EQ(state.pollDirtyState(), 0u);
        state.setOverlayAnimationActive(true);
        EXPECT_EQ(state.pollDirtyState(), DirtyFlag::OVERLAY);
        state.setPivotAnimationEndTime(FrameClock::now() + std::chrono::seconds(10));
        EXPECT_EQ(state.pollDirtyState(), DirtyFlag::CAMERA | DirtyFlag::OVERLAY);
        state.setPivotAnimationEndTime(FrameClock::now() - std::chrono::seconds(1));
        EXPECT_EQ(state.pollDirtyState(), DirtyFlag::OVERLAY);
        state.setOverlayAnimationActive(false);
        EXPECT_EQ(state.pollDirtyState(), 0u);
    }

    TEST_F(RenderingManagerEventsTest, SceneLoadedDisablesGtComparison) {
        SceneManager scene_manager;
        addDatasetCameraWithImage(scene_manager);
        services().set(&scene_manager);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        lfs::core::events::cmd::ToggleGTComparison{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::GTComparison);

        lfs::core::events::state::SceneLoaded{
            .scene = nullptr,
            .path = std::filesystem::path{},
            .type = lfs::core::events::state::SceneLoaded::Type::PLY,
            .num_gaussians = 0}
            .emit();

        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
    }

    TEST_F(RenderingManagerEventsTest, NodeComparisonRequiresTwoVisibleModelsAndExplainsWhy) {
        struct Consumer : lfs::NativeErrorConsumer {
            int notices = 0;
            void on_error(const lfs::ErrorNotification& notification,
                          const lfs::ErrorDeliveryInfo&) noexcept override {
                EXPECT_EQ(notification.error.code(), lfs::ErrorCode::FailedPrecondition);
                EXPECT_EQ(notification.surface, lfs::ErrorSurface::StatusOnly);
                EXPECT_FALSE(notification.error.user_message().empty());
                ++notices;
            }
        } consumer;
        auto subscription = lfs::ErrorBus::instance().subscribe(consumer);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        const auto reject = [&] {
            const auto before = consumer.notices;
            lfs::core::events::cmd::ToggleSplitView{}.emit();
            EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
            EXPECT_EQ(consumer.notices, before + 1);
        };
        reject();
        SceneManager scene_manager;
        services().set(&scene_manager);
        reject();
        auto& scene = scene_manager.getScene();
        scene.addSplat("first", makeTestSplat(0.0f));
        reject();
        const auto second = scene.addSplat("second", makeTestSplat(1.0f));
        scene.setNodeVisibility(second, false);
        reject();
        const auto group = scene.addGroup("hidden group");
        ASSERT_TRUE(scene.reparent(second, group));
        scene.setNodeVisibility(second, true);
        scene.setNodeVisibility(group, false);
        reject();
    }

    TEST_F(RenderingManagerEventsTest, NodeComparisonStillTogglesAndCanAlwaysExit) {
        SceneManager scene_manager;
        services().set(&scene_manager);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto& scene = scene_manager.getScene();
        scene.addSplat("first", makeTestSplat(0.0f));
        const auto second = scene.addSplat("second", makeTestSplat(1.0f));
        auto settings = manager.getSettings();
        settings.split_position = 0.35f;
        settings.split_view_offset = 7;
        manager.updateSettings(settings);
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::NodeComparison);
        EXPECT_FLOAT_EQ(manager.getSettings().split_position, 0.35f);
        EXPECT_EQ(manager.getSettings().split_view_offset, 0u);
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        scene.setNodeVisibility(second, false);
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
    }

    TEST_F(RenderingManagerEventsTest, HidingComparisonModelDisablesSplitAndResetsOffset) {
        SceneManager scene_manager;
        services().set(&scene_manager);
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto& scene = scene_manager.getScene();
        scene.addSplat("first", makeTestSplat(0.0f));
        const auto second = scene.addSplat("second", makeTestSplat(1.0f));
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        auto settings = manager.getSettings();
        settings.split_view_offset = 3;
        settings.split_position = 0.35f;
        manager.updateSettings(settings);
        manager.retainVisibleViews({manager_views.activeView()});
        (void)manager.frameDemandLedger().plan(FrameClock::now());

        scene.setNodeVisibility(second, false);

        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
        EXPECT_EQ(manager.getSettings().split_view_offset, 0u);
        EXPECT_FLOAT_EQ(manager.getSettings().split_position, 0.35f);
        EXPECT_TRUE(manager.frameDemandLedger().plan(FrameClock::now()).present);
        EXPECT_TRUE(manager.frameDemandLedger().plan(FrameClock::now()).empty());
        scene.setNodeVisibility(second, true);
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::NodeComparison);
    }

    TEST_F(RenderingManagerEventsTest, ComparisonUsesEffectiveVisibilityAfterGroupChanges) {
        SceneManager scene_manager;
        services().set(&scene_manager);
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto& scene = scene_manager.getScene();
        const auto group = scene.addGroup("group");
        scene.addSplat("first", makeTestSplat(0.0f));
        const auto second = scene.addSplat("second", makeTestSplat(1.0f));
        ASSERT_TRUE(scene.reparent(second, group));
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        scene.setNodeVisibility(group, false);
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);

        ASSERT_TRUE(scene.reparent(second, lfs::core::NULL_NODE));
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        ASSERT_EQ(manager.getSettings().split_view_mode, SplitViewMode::NodeComparison);
        ASSERT_TRUE(scene.reparent(second, group));
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
    }

    TEST_F(RenderingManagerEventsTest, VisibilityKeepsComparisonWhileTwoModelsRemain) {
        SceneManager scene_manager;
        services().set(&scene_manager);
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto& scene = scene_manager.getScene();
        scene.addSplat("first", makeTestSplat(0.0f));
        scene.addSplat("second", makeTestSplat(1.0f));
        const auto third = scene.addSplat("third", makeTestSplat(2.0f));
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        auto settings = manager.getSettings();
        settings.split_view_offset = 1;
        settings.split_position = 0.35f;
        manager.updateSettings(settings);
        for (const bool visible : {false, true}) {
            scene.setNodeVisibility(third, visible);
            EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::NodeComparison);
            EXPECT_EQ(manager.getSettings().split_view_offset, 1u);
            EXPECT_FLOAT_EQ(manager.getSettings().split_position, 0.35f);
        }
        scene.removeNode("third");
        lfs::core::events::state::PLYRemoved{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::NodeComparison);
        scene.removeNode("second");
        lfs::core::events::state::PLYRemoved{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
    }

    TEST_F(RenderingManagerEventsTest, ExplicitNodeComparisonSlotsAndRemovalFallback) {
        SceneManager scene_manager;
        services().set(&scene_manager);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto& scene = scene_manager.getScene();
        const auto splat_id = scene.addSplat("splat_a", makeTestSplat(0.0f));
        const auto cloud_a = scene.addPointCloud("cloud_a", makeTestPointCloud());
        const auto cloud_b = scene.addPointCloud("cloud_b", makeTestPointCloud());

        // Single-side pin enters NodeComparison and preserves the opposite resolved node.
        ASSERT_TRUE(manager.setSplitViewNode(SplitViewPanelId::Right, cloud_b, true));
        EXPECT_TRUE(manager.isNodeComparisonActive());
        auto [pinned_left, pinned_right] = manager.getSplitViewNodes();
        EXPECT_EQ(pinned_left, std::optional<core::NodeId>{splat_id});
        EXPECT_EQ(pinned_right, std::optional<core::NodeId>{cloud_b});
        auto pair = resolveNodeComparisonPair(scene, manager.getSettings().split_view_offset, pinned_left, pinned_right);
        ASSERT_TRUE(pair.has_value());
        EXPECT_EQ(pair->left.node->id, splat_id);
        EXPECT_EQ(pair->right.node->id, cloud_b);

        // Partial pin (only right pinned) automatically pairs left from visible comparable nodes.
        ASSERT_TRUE(manager.setSplitViewNodes(std::nullopt, cloud_b, true));
        std::tie(pinned_left, pinned_right) = manager.getSplitViewNodes();
        EXPECT_FALSE(pinned_left.has_value());
        EXPECT_EQ(pinned_right, std::optional<core::NodeId>{cloud_b});
        pair = resolveNodeComparisonPair(scene, manager.getSettings().split_view_offset, pinned_left, pinned_right);
        ASSERT_TRUE(pair.has_value());
        EXPECT_EQ(pair->left.node->id, splat_id);
        EXPECT_EQ(pair->right.node->id, cloud_b);

        // Pin both slots explicitly (mixed PointCloud vs Splat).
        ASSERT_TRUE(manager.setSplitViewNodes(cloud_a, splat_id, true));
        std::tie(pinned_left, pinned_right) = manager.getSplitViewNodes();
        EXPECT_EQ(pinned_left, std::optional<core::NodeId>{cloud_a});
        EXPECT_EQ(pinned_right, std::optional<core::NodeId>{splat_id});
        pair = resolveNodeComparisonPair(scene, manager.getSettings().split_view_offset, pinned_left, pinned_right);
        ASSERT_TRUE(pair.has_value());
        EXPECT_EQ(pair->left.node->id, cloud_a);
        EXPECT_EQ(pair->right.node->id, splat_id);

        // Removing the pinned left point cloud clears the stale pin and falls back to the remaining pair.
        scene.removeNodeById(cloud_a);
        EXPECT_TRUE(manager.isNodeComparisonActive());
        std::tie(pinned_left, pinned_right) = manager.getSplitViewNodes();
        EXPECT_FALSE(pinned_left.has_value());
        EXPECT_EQ(pinned_right, std::optional<core::NodeId>{splat_id});
        pair = resolveNodeComparisonPair(scene, manager.getSettings().split_view_offset, pinned_left, pinned_right);
        ASSERT_TRUE(pair.has_value());
        EXPECT_EQ(pair->left.node->id, cloud_b);
        EXPECT_EQ(pair->right.node->id, splat_id);

        // Removing a second node leaves fewer than 2 comparable nodes, disabling NodeComparison.
        scene.removeNodeById(cloud_b);
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
        std::tie(pinned_left, pinned_right) = manager.getSplitViewNodes();
        EXPECT_FALSE(pinned_left.has_value());
        EXPECT_FALSE(pinned_right.has_value());
    }

    TEST_F(RenderingManagerEventsTest, SetSplitViewModePreconditionsAndPinRevalidation) {
        SceneManager scene_manager;
        services().set(&scene_manager);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto& scene = scene_manager.getScene();
        const auto hidden_a = scene.addSplat("hidden_a", makeTestSplat(0.0f));
        const auto hidden_b = scene.addSplat("hidden_b", makeTestSplat(2.0f));
        scene.setNodeVisibility(hidden_a, false);
        scene.setNodeVisibility(hidden_b, false);

        // GT comparison requires dataset images.
        EXPECT_FALSE(manager.setSplitViewMode(SplitViewMode::GTComparison));
        EXPECT_EQ(manager.getSplitViewMode(), SplitViewMode::Disabled);

        // Clearing explicit pins while fewer than 2 visible comparable nodes exist exits NodeComparison.
        ASSERT_TRUE(manager.setSplitViewNodes(hidden_a, hidden_b, true));
        EXPECT_TRUE(manager.isNodeComparisonActive());
        ASSERT_TRUE(manager.setSplitViewNodes(std::nullopt, std::nullopt, true));
        EXPECT_EQ(manager.getSplitViewMode(), SplitViewMode::Disabled);

        // Cycling offset clears pins and exits NodeComparison when no visible pair remains.
        ASSERT_TRUE(manager.setSplitViewNodes(hidden_a, hidden_b, true));
        EXPECT_TRUE(manager.isNodeComparisonActive());
        manager.advanceSplitOffset();
        EXPECT_EQ(manager.getSplitViewMode(), SplitViewMode::Disabled);
    }

    TEST_F(SceneManagerRenderStateTest, NodeComparisonHiddenConsolidatedSplatAndHiddenMeshEligibility) {
        SceneManager manager;
        manager.changeContentType(SceneManager::ContentType::SplatFiles);
        auto& scene = manager.getScene();
        const auto left_id = scene.addSplat("left", makeTestSplat(0.0f));
        const auto right_id = scene.addSplat("right", makeTestSplat(1.0f));
        ASSERT_EQ(scene.consolidateNodeModels(), 2u);

        scene.setNodeVisibility(left_id, false);
        const auto* left_node = scene.getNodeById(left_id);
        ASSERT_NE(left_node, nullptr);
        EXPECT_TRUE(isNodeComparable(scene, *left_node));

        const auto pair = resolveNodeComparisonPair(scene, 0, left_id, right_id);
        ASSERT_TRUE(pair.has_value());
        ASSERT_TRUE(pair->left.splat_slot.has_value());
        ASSERT_TRUE(pair->right.splat_slot.has_value());
        EXPECT_EQ(pair->left.node->id, left_id);
        EXPECT_EQ(pair->right.node->id, right_id);

        // The hidden node keeps its own slot in the shared consolidated model.
        EXPECT_NE(*pair->left.splat_slot, *pair->right.splat_slot);

        auto mesh = std::make_shared<core::MeshData>();
        const auto mesh_id = scene.addMesh("mesh", std::move(mesh));
        ASSERT_NE(mesh_id, core::NULL_NODE);
        const auto* mesh_node = scene.getNodeById(mesh_id);
        ASSERT_NE(mesh_node, nullptr);
        EXPECT_TRUE(isNodeComparable(scene, *mesh_node));
        scene.setNodeVisibility(mesh_id, false);
        EXPECT_FALSE(isNodeComparable(scene, *mesh_node));
    }

    TEST_F(SceneManagerRenderStateTest, HiddenPinnedSplatScopeIsolatesOwnCropVolumesOnly) {
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto visible_a = scene.addSplat("visible_a", makeTestSplat(0.0f));
        const auto hidden_b = scene.addSplat("hidden_b", makeTestSplat(2.0f));
        const auto hidden_c = scene.addSplat("hidden_c", makeTestSplat(4.0f));

        const auto box_a = scene.addCropBox("box_a", visible_a);
        const auto box_b = scene.addCropBox("box_b", hidden_b);
        const auto box_c = scene.addCropBox("box_c", hidden_c);
        scene.getCropBoxData(box_a)->min = {-1.0f, -1.0f, -1.0f};
        scene.getCropBoxData(box_a)->enabled = true;
        scene.getCropBoxData(box_b)->min = {-2.0f, -2.0f, -2.0f};
        scene.getCropBoxData(box_b)->enabled = true;
        scene.getCropBoxData(box_c)->min = {-3.0f, -3.0f, -3.0f};
        scene.getCropBoxData(box_c)->enabled = true;

        core::CropPolygonData poly;
        poly.vertices = {{-1.f, -1.f}, {1.f, -1.f}, {0.f, 1.f}};
        poly.half_depth = 1.0f;
        poly.enabled = true;
        ASSERT_NE(scene.addCropPolygon("poly_a", visible_a, poly), core::NULL_NODE);
        poly.half_depth = 2.0f;
        ASSERT_NE(scene.addCropPolygon("poly_b", hidden_b, poly), core::NULL_NODE);
        poly.half_depth = 3.0f;
        ASSERT_NE(scene.addCropPolygon("poly_c", hidden_c, poly), core::NULL_NODE);

        scene.setNodeVisibility(hidden_b, false);
        scene.setNodeVisibility(hidden_c, false);

        Viewport viewport(640, 480);
        auto state = manager.buildRenderState();
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = state,
            .settings = RenderSettings{},
            .render_size = {640, 480},
        };
        const auto* hidden_b_node = scene.getNodeById(hidden_b);
        ASSERT_NE(hidden_b_node, nullptr);

        auto request = buildViewportRenderRequest(ctx, {640, 480});
        applyNodeComparisonNodeScope(
            request.scene, request.filters, request.overlay, ctx, *hidden_b_node, -1);
        ASSERT_EQ(request.filters.crop_regions.size(), 1u);
        EXPECT_EQ(request.filters.crop_regions.front().bounds.min, glm::vec3(-2.0f));
        EXPECT_EQ(request.filters.crop_regions.front().parent_node_index, 0);
        ASSERT_EQ(request.filters.crop_polygon_regions.size(), 1u);
        EXPECT_FLOAT_EQ(request.filters.crop_polygon_regions.front().bounds.half_depth, 2.0f);
        EXPECT_EQ(request.filters.crop_polygon_regions.front().parent_node_index, 0);

        scopeSceneRenderStateToVisibleSplatNode(state, scene, *hidden_b_node, -1, glm::mat4(1.0f));
        ASSERT_EQ(state.cropboxes.size(), 1u);
        EXPECT_EQ(state.cropboxes.front().parent_splat_id, hidden_b);
        EXPECT_EQ(state.cropboxes.front().parent_node_index, 0);
        ASSERT_EQ(state.crop_polygons.size(), 1u);
        EXPECT_EQ(state.crop_polygons.front().parent_splat_id, hidden_b);
        EXPECT_EQ(state.crop_polygons.front().parent_node_index, 0);
    }

    TEST_F(RenderingManagerEventsTest, VisibilityPreservesOtherViewModes) {
        SceneManager scene_manager;
        addDatasetCameraWithImage(scene_manager);
        services().set(&scene_manager);
        screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto& scene = scene_manager.getScene();
        const auto model = scene.addSplat("model", makeTestSplat(0.0f));
        const auto active = manager_views.activeView();
        for (const bool independent : {false, true}) {
            if (independent) {
                const auto second = manager_views.screen().split(
                    screen::AreaId{active}, screen::SplitAxis::Columns, 0.5f);
                ASSERT_TRUE(manager_views.viewSettings(second.value).has_value());
            }
            const auto view_ids = manager_views.screen().views();
            for (const auto mode : {SplitViewMode::Disabled, SplitViewMode::GTComparison}) {
                auto settings = manager.getSettings();
                settings.split_view_mode = mode;
                manager.updateSettings(settings);
                const auto before = manager.getSettings();
                for (const bool visible : {false, true}) {
                    scene.setNodeVisibility(model, visible);
                    const auto after = manager.getSettings();
                    EXPECT_EQ(manager_views.activeView(), active);
                    EXPECT_EQ(manager_views.screen().views(), view_ids);
                    EXPECT_EQ(after.split_view_mode, before.split_view_mode);
                    EXPECT_EQ(after.equirectangular, before.equirectangular);
                    EXPECT_EQ(after.show_camera_frustums, before.show_camera_frustums);
                    EXPECT_EQ(after.split_view_offset, before.split_view_offset);
                    EXPECT_EQ(after.split_position, before.split_position);
                }
            }
        }
    }

    TEST_F(RenderingManagerEventsTest, RejectedNodeComparisonPreservesIndependentView) {
        SceneManager scene_manager;
        services().set(&scene_manager);
        scene_manager.getScene().addSplat("model", makeTestSplat(0.0f));
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        const auto second = manager_views.screen().split(
            screen::AreaId{manager_views.activeView()}, screen::SplitAxis::Columns, 0.5f);
        const auto active = manager_views.activeView();
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
        EXPECT_EQ(manager_views.activeView(), active);
        EXPECT_TRUE(manager_views.viewSettings(second.value).has_value());
    }

    TEST_F(RenderingManagerEventsTest, GroundTruthModeChangesPublishRenderSettings) {
        SceneManager scene_manager;
        addDatasetCameraWithImage(scene_manager);
        services().set(&scene_manager);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto settings = manager.getSettings();
        settings.show_camera_frustums = false;
        manager.updateSettings(settings);

        const auto before_enter = app_store().render_settings_generation.get();
        lfs::core::events::cmd::ToggleGTComparison{}.emit();
        ASSERT_TRUE(manager.isGTComparisonActive());
        EXPECT_GT(app_store().render_settings_generation.get(), before_enter);

        const auto before_exit = app_store().render_settings_generation.get();
        lfs::core::events::state::SceneCleared{}.emit();
        EXPECT_FALSE(manager.isGTComparisonActive());
        EXPECT_GT(app_store().render_settings_generation.get(), before_exit);
    }

    TEST_F(RenderingManagerEventsTest, RejectedNodeComparisonPreservesGroundTruthView) {
        SceneManager scene_manager;
        addDatasetCameraWithImage(scene_manager);
        services().set(&scene_manager);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        lfs::core::events::cmd::ToggleGTComparison{}.emit();
        ASSERT_EQ(manager.getSettings().split_view_mode, SplitViewMode::GTComparison);
        const auto before = manager.getSettings();
        lfs::core::events::cmd::ToggleSplitView{}.emit();
        const auto after = manager.getSettings();
        EXPECT_EQ(after.split_view_mode, SplitViewMode::GTComparison);
        EXPECT_EQ(after.equirectangular, before.equirectangular);
        EXPECT_EQ(after.show_camera_frustums, before.show_camera_frustums);
    }

    TEST_F(RenderingManagerEventsTest, ViewerCannotEnterGtComparisonThroughCommand) {
        services().clear();
        SceneManager scene_manager;
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        services().set(&scene_manager);
        services().set(&manager);

        lfs::core::events::cmd::ToggleGTComparison{}.emit();

        EXPECT_FALSE(manager.isGTComparisonActive());
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
    }

    TEST_F(RenderingManagerEventsTest, SceneClearedDisablesGtComparison) {
        SceneManager scene_manager;
        addDatasetCameraWithImage(scene_manager);
        services().set(&scene_manager);
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        lfs::core::events::cmd::ToggleGTComparison{}.emit();
        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::GTComparison);

        lfs::core::events::state::SceneCleared{}.emit();

        EXPECT_EQ(manager.getSettings().split_view_mode, SplitViewMode::Disabled);
    }

    TEST_F(RenderingManagerEventsTest, SceneClearedDiscardsTemporaryProjectionBackend) {
        using Backend = lfs::rendering::GaussianRasterBackend;
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto event = lfs::core::events::ui::RenderSettingsChanged{};
        event.equirectangular = true;
        event.emit();
        lfs::core::events::state::SceneCleared{}.emit();

        auto settings = manager.getSettings();
        settings.equirectangular = false;
        settings.raster_backend = Backend::ThreeDgut;
        settings.gut = true;
        manager.updateSettings(settings);
        EXPECT_EQ(manager.getSettings().raster_backend, Backend::ThreeDgut);
        EXPECT_TRUE(manager.getSettings().gut);
    }

    TEST_F(RenderingManagerEventsTest, RenderSettingsChangedEquirectangularRestoresBackend) {
        using Backend = lfs::rendering::GaussianRasterBackend;
        for (const auto backend : {Backend::ThreeDgs, Backend::ThreeDgut}) {
            lfs::vis::screen::ScreenService manager_views;
            RenderingManager manager{manager_views};
            auto settings = manager.getSettings();
            settings.raster_backend = backend;
            settings.gut = lfs::rendering::isGutBackend(backend);
            manager.updateSettings(settings);
            for (int cycle = 0; cycle < 3; ++cycle) {
                for (const bool enabled : {true, true, false, false}) {
                    auto event = lfs::core::events::ui::RenderSettingsChanged{};
                    event.equirectangular = enabled;
                    event.emit();
                    EXPECT_EQ(manager.getSettings().raster_backend, backend);
                    EXPECT_EQ(manager.getSettings().gut, lfs::rendering::isGutBackend(backend));
                    auto effective = manager.getSettings();
                    enforceProjectionBackend(effective);
                    EXPECT_EQ(effective.raster_backend, enabled ? Backend::ThreeDgut : backend);
                }
            }
        }
    }

    TEST_F(RenderingManagerEventsTest,
           RenderSettingsChangedEquirectangularPreservesSceneBackend) {
        using Backend = lfs::rendering::GaussianRasterBackend;

        lfs::vis::screen::ScreenService manager_views;

        RenderingManager manager{manager_views};
        auto settings = manager.getSettings();
        settings.raster_backend = Backend::ThreeDgs;
        settings.gut = false;
        settings.equirectangular = false;
        manager.updateSettings(settings);

        auto event = lfs::core::events::ui::RenderSettingsChanged{};
        event.equirectangular = true;
        event.emit();

        settings = manager.getSettings();
        EXPECT_TRUE(settings.equirectangular);
        EXPECT_EQ(settings.raster_backend, Backend::ThreeDgs);
        EXPECT_FALSE(settings.gut);
        lfs::vis::enforceProjectionBackend(settings);
        EXPECT_EQ(settings.raster_backend, Backend::ThreeDgut);
        EXPECT_TRUE(settings.gut);
    }

    TEST_F(RenderingManagerEventsTest,
           EnablingDepthFilterMigratesConstructorDefaultPositiveZBox) {
        lfs::vis::screen::ScreenService manager_views;
        RenderingManager manager{manager_views};
        auto settings = manager.getSettings();
        ASSERT_FALSE(settings.depth_filter_enabled);
        ASSERT_EQ(settings.depth_filter_min.z, 0.0f);
        ASSERT_EQ(settings.depth_filter_max.z, 100.0f);

        settings.depth_filter_enabled = true;
        manager.updateSettings(settings);

        settings = manager.getSettings();
        EXPECT_EQ(settings.depth_filter_min.z, -100.0f);
        EXPECT_EQ(settings.depth_filter_max.z, 0.0f);

        manager.updateSettings(settings);
        settings = manager.getSettings();
        EXPECT_EQ(settings.depth_filter_min.z, -100.0f);
        EXPECT_EQ(settings.depth_filter_max.z, 0.0f);
    }

    TEST(OverlayParamPackingTest, GTComparisonRenderCameraReplacesDrawAndContainmentIntrinsics) {
        using lfs::core::Camera;
        using lfs::core::CameraModelType;
        using lfs::core::Device;
        using lfs::core::Tensor;

        Camera camera(
            Tensor::from_vector({1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}, {size_t{3}, size_t{3}}, Device::CPU),
            Tensor::from_vector({0.0f, 0.0f, 0.0f}, {size_t{3}}, Device::CPU),
            500.0f, 600.0f, 320.0f, 240.0f,
            Tensor(), Tensor(), CameraModelType::PINHOLE,
            "test.png", {}, {}, 640, 480, 7);
        glm::mat4 scene_transform(1.0f);
        scene_transform = glm::translate(scene_transform, glm::vec3(1.0f, 2.0f, 3.0f));
        scene_transform = glm::scale(scene_transform, glm::vec3(2.0f, 3.0f, 4.0f));
        const auto render_camera = detail::buildGTRenderCamera(camera, {1280, 960}, scene_transform);
        ASSERT_TRUE(render_camera.has_value());

        lfs::rendering::FrameView frame_view{};
        frame_view.intrinsics_override = lfs::rendering::CameraIntrinsics{
            .focal_x = 111.0f,
            .focal_y = 122.0f,
            .center_x = 133.0f,
            .center_y = 144.0f};
        frame_view.containment_intrinsics = lfs::rendering::CameraIntrinsics{
            .focal_x = 211.0f,
            .focal_y = 222.0f,
            .center_x = 233.0f,
            .center_y = 244.0f};
        bool equirectangular = true;
        applyGTComparisonRenderCamera(frame_view, equirectangular, *render_camera);

        ASSERT_TRUE(frame_view.intrinsics_override.has_value());
        ASSERT_TRUE(frame_view.containment_intrinsics.has_value());
        EXPECT_FLOAT_EQ(frame_view.intrinsics_override->focal_x, 1000.0f);
        EXPECT_FLOAT_EQ(frame_view.intrinsics_override->focal_y, 1200.0f);
        EXPECT_FLOAT_EQ(frame_view.intrinsics_override->center_x, 640.0f);
        EXPECT_FLOAT_EQ(frame_view.intrinsics_override->center_y, 480.0f);
        EXPECT_FLOAT_EQ(frame_view.containment_intrinsics->focal_x, 1000.0f);
        EXPECT_FLOAT_EQ(frame_view.containment_intrinsics->focal_y, 1200.0f);
        EXPECT_FLOAT_EQ(frame_view.containment_intrinsics->center_x, 640.0f);
        EXPECT_FLOAT_EQ(frame_view.containment_intrinsics->center_y, 480.0f);
        EXPECT_FALSE(frame_view.orthographic);
        EXPECT_FLOAT_EQ(frame_view.ortho_scale, lfs::rendering::DEFAULT_ORTHO_SCALE);
        EXPECT_FALSE(equirectangular);
    }

    TEST(OverlayParamPackingTest, OverlayParamsCarryUnjitteredContainmentIntrinsics) {
        lfs::rendering::ViewportRenderRequest request{};
        request.frame_view.size = {640, 480};
        request.frame_view.intrinsics_override = lfs::rendering::CameraIntrinsics{
            .focal_x = 111.0f,
            .focal_y = 122.0f,
            .center_x = 133.25f,
            .center_y = 144.125f};
        request.frame_view.containment_intrinsics = lfs::rendering::CameraIntrinsics{
            .focal_x = 211.0f,
            .focal_y = 222.0f,
            .center_x = 233.0f,
            .center_y = 244.0f};
        request.filters.view_volume = lfs::rendering::BoundingBox{
            .min = glm::vec3(-1.0f),
            .max = glm::vec3(1.0f),
            .transform = glm::mat4(1.0f)};
        request.filters.screen_window = lfs::rendering::SelectionScreenWindow{};

        const auto packed = detail::buildOverlayParamsCpuFloats(request, false, false, false, 0, false);
        ASSERT_TRUE(packed.has_value());
        const std::size_t base = static_cast<std::size_t>(detail::ViewIntrinsics) * 4u;
        EXPECT_FLOAT_EQ((*packed)[base + 0], 211.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 1], 222.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 2], 233.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 3], 244.0f);
    }

    TEST(OverlayParamPackingTest, OverlayParamsSlotTwelveStaysZeroWithoutContainmentIntrinsics) {
        lfs::rendering::ViewportRenderRequest request{};
        request.frame_view.size = {640, 480};
        request.frame_view.intrinsics_override = lfs::rendering::CameraIntrinsics{
            .focal_x = 111.0f,
            .focal_y = 122.0f,
            .center_x = 133.0f,
            .center_y = 144.0f};
        request.filters.view_volume = lfs::rendering::BoundingBox{
            .min = glm::vec3(-1.0f),
            .max = glm::vec3(1.0f),
            .transform = glm::mat4(1.0f)};
        request.filters.screen_window = lfs::rendering::SelectionScreenWindow{};

        const auto packed = detail::buildOverlayParamsCpuFloats(request, false, false, false, 0, false);
        ASSERT_TRUE(packed.has_value());
        const std::size_t base = static_cast<std::size_t>(detail::ViewIntrinsics) * 4u;
        EXPECT_FLOAT_EQ((*packed)[base + 0], 0.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 1], 0.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 2], 0.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 3], 0.0f);
    }

    TEST(OverlayParamPackingTest, OverlayParamsSlotTwelveStaysZeroForOrthographic) {
        lfs::rendering::ViewportRenderRequest request{};
        request.frame_view.size = {640, 480};
        request.frame_view.orthographic = true;
        request.frame_view.containment_intrinsics = lfs::rendering::CameraIntrinsics{
            .focal_x = 211.0f,
            .focal_y = 222.0f,
            .center_x = 233.0f,
            .center_y = 244.0f};
        request.filters.view_volume = lfs::rendering::BoundingBox{
            .min = glm::vec3(-1.0f),
            .max = glm::vec3(1.0f),
            .transform = glm::mat4(1.0f)};
        request.filters.screen_window = lfs::rendering::SelectionScreenWindow{};

        const auto packed = detail::buildOverlayParamsCpuFloats(request, false, false, false, 0, false);
        ASSERT_TRUE(packed.has_value());
        const std::size_t base = static_cast<std::size_t>(detail::ViewIntrinsics) * 4u;
        EXPECT_FLOAT_EQ((*packed)[base + 0], 0.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 1], 0.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 2], 0.0f);
        EXPECT_FLOAT_EQ((*packed)[base + 3], 0.0f);
    }

    TEST(OverlayParamPackingTest, OverlayParamLayoutAndAnisotropicScreenWindowPacking) {
        static_assert(detail::ViewIntrinsics == 12);
        static_assert(detail::ViewWindow == 206);
        static_assert(detail::ParamCount == 207);

        lfs::rendering::ViewportRenderRequest request{};
        request.frame_view.size = {640, 480};
        request.filters.view_volume = lfs::rendering::BoundingBox{
            .min = glm::vec3(-1.0f),
            .max = glm::vec3(1.0f),
            .transform = glm::mat4(1.0f)};
        request.filters.screen_window = lfs::rendering::SelectionScreenWindow{
            .scale_x = 0.25f,
            .scale_y = 0.75f,
            .offset_x = 0.15f,
            .offset_y = -0.35f,
        };

        const auto packed = detail::buildOverlayParamsCpuFloats(request, false, false, false, 0, false);
        ASSERT_TRUE(packed.has_value());

        const std::size_t view_flags_base = static_cast<std::size_t>(detail::ViewFlags) * 4u;
        EXPECT_FLOAT_EQ((*packed)[view_flags_base + 3], 0.0f);

        const std::size_t view_window_base = static_cast<std::size_t>(detail::ViewWindow) * 4u;
        EXPECT_FLOAT_EQ((*packed)[view_window_base + 0], 0.25f);
        EXPECT_FLOAT_EQ((*packed)[view_window_base + 1], 0.75f);
        EXPECT_FLOAT_EQ((*packed)[view_window_base + 2], 0.0f);
        EXPECT_FLOAT_EQ((*packed)[view_window_base + 3], 0.0f);
    }

    TEST(OverlayParamPackingTest, ViewWindowZPacksDepthWindowDragPreviewFlag) {
        const std::size_t view_window_base = static_cast<std::size_t>(detail::ViewWindow) * 4u;

        lfs::rendering::ViewportRenderRequest preview_on{};
        preview_on.frame_view.size = {640, 480};
        preview_on.filters.view_volume = lfs::rendering::BoundingBox{
            .min = glm::vec3(-1.0f),
            .max = glm::vec3(1.0f),
            .transform = glm::mat4(1.0f)};
        preview_on.filters.screen_window = lfs::rendering::SelectionScreenWindow{
            .scale_x = 0.25f,
            .scale_y = 0.75f,
            .drag_preview = true,
        };

        const auto packed_on =
            detail::buildOverlayParamsCpuFloats(preview_on, false, false, false, 0, false);
        ASSERT_TRUE(packed_on.has_value());
        EXPECT_FLOAT_EQ((*packed_on)[view_window_base + 2], 1.0f);
        EXPECT_FLOAT_EQ((*packed_on)[view_window_base + 3], 0.0f);

        lfs::rendering::ViewportRenderRequest preview_off = preview_on;
        preview_off.filters.screen_window->drag_preview = false;

        const auto packed_off =
            detail::buildOverlayParamsCpuFloats(preview_off, false, false, false, 0, false);
        ASSERT_TRUE(packed_off.has_value());
        EXPECT_FLOAT_EQ((*packed_off)[view_window_base + 2], 0.0f);
        EXPECT_FLOAT_EQ((*packed_off)[view_window_base + 3], 0.0f);
    }

    class DepthWindowGtHookTest : public ::testing::Test {
    protected:
        void SetUp() override {
            lfs::event::EventBridge::instance().clear_all();
            lfs::vis::services().clear();
            lfs::vis::op::undoHistory().clear();

            options_.show_startup_overlay = false;
            options_.width = 200;
            options_.height = 200;
            viewer_ = std::make_unique<lfs::vis::VisualizerImpl>(options_);
            viewer_->initializeTools();

            rendering_manager_ = viewer_->getRenderingManager();
            selection_tool_ = viewer_->getSelectionTool();
            ASSERT_NE(rendering_manager_, nullptr);
            ASSERT_NE(selection_tool_, nullptr);

            const std::vector<float> means_data{0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
            const std::vector<float> rotation_data{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
            auto means = lfs::core::Tensor::from_vector(means_data, {size_t{2}, size_t{3}}, lfs::core::Device::GPU).to(lfs::core::DataType::Float32);
            auto sh0 = lfs::core::Tensor::zeros({size_t{2}, size_t{1}, size_t{3}}, lfs::core::Device::GPU, lfs::core::DataType::Float32);
            auto shN = lfs::core::Tensor::zeros({size_t{2}, size_t{3}, size_t{3}}, lfs::core::Device::GPU, lfs::core::DataType::Float32);
            auto scaling = lfs::core::Tensor::zeros({size_t{2}, size_t{3}}, lfs::core::Device::GPU, lfs::core::DataType::Float32);
            auto rotation = lfs::core::Tensor::from_vector(rotation_data, {size_t{2}, size_t{4}}, lfs::core::Device::GPU).to(lfs::core::DataType::Float32);
            auto opacity = lfs::core::Tensor::zeros({size_t{2}, size_t{1}}, lfs::core::Device::GPU, lfs::core::DataType::Float32);
            viewer_->getSceneManager()->getScene().addSplat(
                "depth_window_test",
                std::make_unique<lfs::core::SplatData>(1, std::move(means), std::move(sh0), std::move(shN), std::move(scaling), std::move(rotation), std::move(opacity), 1.0f));
            viewer_->getSceneManager()->initSelectionService();
            if (auto* const service = viewer_->getSceneManager()->getSelectionService()) {
                service->setTestingViewport({
                    .x = 0.0f,
                    .y = 0.0f,
                    .width = static_cast<float>(options_.width),
                    .height = static_cast<float>(options_.height),
                    .render_width = options_.width,
                    .render_height = options_.height,
                });
            }
            selection_tool_->setEnabled(true);

            auto settings = rendering_manager_->getSettings();
            settings.depth_filter_enabled = true;
            settings.depth_filter_scale_x = 0.5f;
            settings.depth_filter_scale_y = 0.5f;
            rendering_manager_->updateSettings(settings);
            selection_tool_->setDepthFilterEnabled(true);
        }

        void TearDown() override {
            lfs::vis::op::operators().cancelModalOperator();
            lfs::event::EventBridge::instance().clear_all();
            lfs::vis::services().clear();
            viewer_.reset();
            lfs::vis::op::undoHistory().clear();
        }

        bool startDepthDrag() {
            lfs::vis::op::OperatorProperties props;
            props.set("x", 10.0);
            props.set("y", 10.0);
            props.set("viewport_x", 0.0f);
            props.set("viewport_y", 0.0f);
            props.set("viewport_width", static_cast<float>(options_.width));
            props.set("viewport_height", static_cast<float>(options_.height));
            props.set("modifiers", lfs::vis::input::KEYMOD_SHIFT | lfs::vis::input::KEYMOD_ALT);
            const auto result = lfs::vis::op::operators().invoke(lfs::vis::op::BuiltinOp::DepthWindowDrag, &props);
            return result.status == lfs::vis::op::OperatorResult::RUNNING_MODAL;
        }

        lfs::vis::ViewerOptions options_{};
        std::unique_ptr<lfs::vis::VisualizerImpl> viewer_;
        lfs::vis::RenderingManager* rendering_manager_ = nullptr;
        lfs::vis::tools::SelectionTool* selection_tool_ = nullptr;
    };

    TEST_F(DepthWindowGtHookTest, GtToggleCancelsDepthWindowDragAndClearsHover) {
        addDatasetCameraWithImage(*viewer_->getSceneManager());
        ASSERT_TRUE(startDepthDrag());
        const op::ModalEvent move{
            .type = op::ModalEvent::Type::MOUSE_MOVE,
            .data = MouseMoveEvent{
                .position = {60.0, 60.0},
                .delta = {50.0, 50.0},
            },
        };
        ASSERT_EQ(op::operators().dispatchModalEvent(move), op::OperatorResult::RUNNING_MODAL);
        ASSERT_TRUE(rendering_manager_->depthWindowDragPreview());
        (void)lfs::vis::op::updateDepthWindowHover(rendering_manager_->activeViewId(),
                                                   glm::vec2(50.0f, 50.0f),
                                                   glm::vec4(0.0f, 0.0f, static_cast<float>(options_.width), static_cast<float>(options_.height)),
                                                   true);

        lfs::core::events::cmd::ToggleGTComparison{}.emit();

        EXPECT_FALSE(rendering_manager_->depthWindowDragPreview());
        EXPECT_FALSE(lfs::vis::op::operators().hasModalOperator());
        EXPECT_FALSE(lfs::vis::op::depthWindowOverlayState().visible);
        EXPECT_EQ(lfs::vis::op::depthWindowOverlayState().hovered_handle, lfs::vis::op::DepthWindowHandle::None);
    }

    // Catches the scene-change handler counting splat models only: a splat and a mesh
    // are a valid split pair, so an unrelated visibility change must keep the drag.
    TEST_F(DepthWindowGtHookTest, VisibilityChangeKeepsDragWhileSplitPairsSplatWithMesh) {
        auto& scene = viewer_->getSceneManager()->getScene();
        auto mesh = std::make_shared<lfs::core::MeshData>();
        mesh->vertices = lfs::core::Tensor::from_vector(
            std::vector<float>{0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f}, {3, 3}, lfs::core::Device::CPU);
        mesh->indices = lfs::core::Tensor::from_vector(
            std::vector<int32_t>{0, 1, 2}, {1, 3}, lfs::core::Device::CPU);
        scene.addMesh("split_mesh", mesh);
        const auto spare = scene.addMesh("spare_mesh", mesh);
        scene.setNodeVisibility(spare, false);
        ASSERT_EQ(nodeComparisonNodes(scene).size(), 2u);

        auto settings = rendering_manager_->getSettings();
        settings.split_view_mode = SplitViewMode::NodeComparison;
        rendering_manager_->updateSettings(settings);
        ASSERT_TRUE(startDepthDrag());
        const op::ModalEvent move{
            .type = op::ModalEvent::Type::MOUSE_MOVE,
            .data = MouseMoveEvent{
                .position = {60.0, 60.0},
                .delta = {50.0, 50.0},
            },
        };
        ASSERT_EQ(op::operators().dispatchModalEvent(move), op::OperatorResult::RUNNING_MODAL);
        ASSERT_TRUE(rendering_manager_->depthWindowDragPreview());

        scene.setNodeVisibility(spare, true);
        scene.setNodeVisibility(spare, false);

        EXPECT_TRUE(rendering_manager_->depthWindowDragPreview());
        EXPECT_TRUE(op::operators().hasModalOperator());
        EXPECT_EQ(rendering_manager_->getSettings().split_view_mode, SplitViewMode::NodeComparison);
        op::operators().cancelModalOperator();
    }

    TEST_F(DepthWindowGtHookTest, GtToggleLeavesUnrelatedSelectionStrokeModalActive) {
        lfs::vis::op::OperatorProperties stroke_props;
        stroke_props.set("mode", 0);
        stroke_props.set("op", 0);
        stroke_props.set("x", 30.0);
        stroke_props.set("y", 30.0);
        const auto stroke = lfs::vis::op::operators().invoke(lfs::vis::op::BuiltinOp::SelectionStroke, &stroke_props);
        ASSERT_EQ(stroke.status, lfs::vis::op::OperatorResult::RUNNING_MODAL);

        lfs::core::events::cmd::ToggleGTComparison{}.emit();

        EXPECT_TRUE(lfs::vis::op::operators().hasModalOperator());
        EXPECT_EQ(lfs::vis::op::operators().activeModalId(), "selection.stroke");
        lfs::vis::op::operators().cancelModalOperator();
    }

    TEST_F(GTComparisonAsyncTest, EmptyIndependentSplitSkipsMeshPanels) {
        // A second 3D view is its own viewport here. A ground-truth split with no
        // triangle meshes still publishes the composite and allocates no mesh panels.
        settings.split_view_mode = SplitViewMode::GTComparison;
        manager->updateSettings(settings);
        refreshReference();
        const auto frame = vulkanViewRenderState(
                               manager->viewState(manager_views.activeView()))
                               .mesh_frame;

        ASSERT_TRUE(frame.split_view.enabled);
        EXPECT_TRUE(frame.items.empty());
        EXPECT_EQ(frame.panels.capacity(), 0u);
    }

    TEST(MeshDepthSourceTest, UsesOnlyReadyPaneDepth) {
        VulkanViewportPassParams params;
        params.split_view.enabled = true;
        params.mesh_panels.emplace_back();
        EXPECT_FALSE(meshUsesLeftDepth(params, false));
        EXPECT_FALSE(meshUsesLeftDepth(params, true));
        params.split_view.left.depth_blit.depth = std::make_shared<lfs::core::Tensor>();
        EXPECT_TRUE(meshUsesLeftDepth(params, true));
        params.mesh_panels.clear();
        EXPECT_FALSE(meshUsesLeftDepth(params, true));
    }

} // namespace lfs::vis

namespace lfs::vis::gui {
    template <typename Volume>
    class VolumeGuideVisibilityTest : public ::testing::Test {};
    using GuideVolumes = ::testing::Types<core::Scene::RenderableCropBox, core::Scene::RenderableEllipsoid>;
    TYPED_TEST_SUITE(VolumeGuideVisibilityTest, GuideVolumes);

    TYPED_TEST(VolumeGuideVisibilityTest, SelectionGuideIgnoresHiddenCropHelper) {
        const std::vector<TypeParam> volumes{{.node_id = 7, .effectively_visible = false}};
        EXPECT_TRUE(activeVolumeGuideVisible(false, 7, volumes));
    }

    TYPED_TEST(VolumeGuideVisibilityTest, SelectionGuideSurvivesMissingCropSnapshot) {
        EXPECT_TRUE(activeVolumeGuideVisible(false, 7, std::vector<TypeParam>{}));
    }

    TYPED_TEST(VolumeGuideVisibilityTest, ExistingGuideVisibilityIsPreserved) {
        const std::vector<TypeParam> volumes{
            {.node_id = 7, .effectively_visible = false},
            {.node_id = 8, .effectively_visible = true}};
        EXPECT_TRUE(activeVolumeGuideVisible(false, core::NULL_NODE, volumes));
        EXPECT_TRUE(activeVolumeGuideVisible(false, 8, volumes));
        EXPECT_FALSE(activeVolumeGuideVisible(true, core::NULL_NODE, volumes));
        EXPECT_FALSE(activeVolumeGuideVisible(true, 7, volumes));
        EXPECT_TRUE(activeVolumeGuideVisible(true, 8, volumes));
        EXPECT_FALSE(activeVolumeGuideVisible(true, 9, volumes));
    }

    TEST_F(SceneManagerRenderStateTest, RawPointSourceClipboardPreservesHintInNodesAndGroups) {
        for (const bool grouped : {false, true}) {
            SceneManager manager;
            manager.changeContentType(SceneManager::ContentType::SplatFiles);
            auto& scene = manager.getScene();
            const auto parent = grouped ? scene.addGroup("Source group") : core::NULL_NODE;
            const auto id = scene.addSplat("Raw source", makeTwoPointTestSplat(0.f, 1.f), parent);
            scene.getNodeById(id)->point_cloud_source = true;
            manager.selectNode(grouped ? parent : id);
            ASSERT_TRUE(manager.copySelectedNodes());
            const auto pasted = manager.pasteNodes();
            ASSERT_EQ(pasted.size(), 1u);
            const auto* root = scene.getNode(pasted.front());
            ASSERT_NE(root, nullptr);
            const auto* cloud = grouped ? scene.getNodeById(root->children.front()) : root;
            ASSERT_NE(cloud, nullptr);
            ASSERT_NE(cloud->model, nullptr);
            EXPECT_TRUE(cloud->point_cloud_source);
        }
    }

    TEST_F(SceneManagerRenderStateTest, PointNodePreviewIsSlicedOnlyForEditedNode) {
        using core::DataType;
        using core::Device;
        using core::Tensor;
        SceneManager manager;
        auto& scene = manager.getScene();
        const auto left = scene.addSplat("left", makeTwoPointTestSplat(0.f, 1.f));
        const auto right = scene.addSplat("right", makeTwoPointTestSplat(2.f, 3.f));
        manager.selectNode(right);
        scene.setSelection({3});
        Viewport viewport(640, 480);
        Tensor preview = Tensor::from_vector(std::vector<int>{0, 0, 1, 0}, {size_t{4}}, Device::CPU).to(DataType::UInt8);
        const FrameContext ctx{
            .viewport = viewport,
            .scene_manager = &manager,
            .model = manager.getModelForRendering(),
            .scene_state = manager.buildRenderState(),
            .settings = RenderSettings{},
            .render_size = {640, 480},
            .gaussian_selection_visible = true,
            .cursor_preview = {.active = true, .add_mode = false, .preview_selection = &preview},
        };
        const std::vector<glm::mat4> transforms{glm::mat4(1.f)};
        auto a = buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(left), {320, 480}, transforms);
        auto b = buildPointCloudNodeRenderRequest(ctx, scene, *scene.getNodeById(right), {320, 480}, transforms);
        for (const auto* request : {&a, &b}) {
            ASSERT_NE(request->overlay.selection_mask, nullptr);
            EXPECT_EQ(request->overlay.selection_mask->numel(), 2u);
        }
        const auto left_mask = a.overlay.selection_mask->cpu();
        const auto right_mask = b.overlay.selection_mask->cpu();
        EXPECT_EQ(left_mask.ptr<std::uint8_t>()[1], 0);
        EXPECT_NE(right_mask.ptr<std::uint8_t>()[1], 0);
        EXPECT_EQ(a.overlay.transient_mask.mask, nullptr);
        ASSERT_NE(b.overlay.transient_mask.mask, nullptr);
        EXPECT_EQ(b.overlay.transient_mask.mask->numel(), 2u);
        EXPECT_EQ(b.overlay.transient_mask.mask->ptr<std::uint8_t>()[0], 1);
        EXPECT_EQ(b.overlay.transient_mask.mask->ptr<std::uint8_t>()[1], 0);
        EXPECT_FALSE(b.overlay.transient_mask.additive);
    }

} // namespace lfs::vis::gui
