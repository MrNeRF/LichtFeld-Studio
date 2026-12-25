/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "visualizer/app_store.hpp"

#include <mutex>

namespace lfs::vis {

    namespace {
        std::mutex& slamProgressOwnerMutex() {
            static std::mutex mutex;
            return mutex;
        }

        const void*& slamProgressOwner() {
            static const void* owner = nullptr;
            return owner;
        }
    } // namespace

    AppStore::AppStore()
        : iteration(store_, Field::Iteration, "iteration", 0),
          total_iterations(store_, Field::TotalIterations, "total_iterations", 0),
          loss(store_, Field::Loss, "loss", 0.0f),
          num_gaussians(store_, Field::NumGaussians, "num_gaussians", 0),
          max_gaussians(store_, Field::MaxGaussians, "max_gaussians", 0),
          training_running(store_, Field::TrainingRunning, "training_running", false),
          training_state(store_, Field::TrainingState, "training_state", std::string("idle")),
          trainer_loaded(store_, Field::TrainerLoaded, "trainer_loaded", false),
          eval_psnr(store_, Field::EvalPsnr, "eval_psnr", std::optional<float>{}),
          eval_ssim(store_, Field::EvalSsim, "eval_ssim", std::optional<float>{}),
          eval_lpips(store_, Field::EvalLpips, "eval_lpips", std::optional<float>{}),
          scene_generation(store_, Field::SceneGeneration, "scene_generation", 0),
          stored_session_generation(store_, Field::StoredSessionGeneration, "stored_session_generation", 0),
          selection_generation(store_, Field::SelectionGeneration, "selection_generation", 0),
          mode_text(store_, Field::ModeText, "mode_text", std::string{}),
          camera_metrics(store_, Field::CameraMetricsValue, "camera_metrics", std::optional<CameraMetrics>{}),
          gt_metrics_overlay_config(store_,
                                    Field::GTMetricsOverlayConfigValue,
                                    "gt_metrics_overlay_config",
                                    GTMetricsOverlayConfig{}),
          perf_hud(store_, Field::PerfHudValue, "perf_hud", PerfHud{}),
          active_tool(store_, Field::ActiveTool, "active_tool", std::string{}),
          active_submode(store_, Field::ActiveSubmode, "active_submode", std::string{}),
          transform_space(store_, Field::TransformSpaceValue, "transform_space", 0),
          pivot_mode(store_, Field::PivotModeValue, "pivot_mode", 0),
          multi_transform_mode(store_, Field::MultiTransformModeValue, "multi_transform_mode", 0),
          import_overlay_state(store_, Field::ImportOverlayStateValue, "import_overlay_state", ImportOverlayState{}),
          account_state(store_, Field::AccountStateValue, "account_state", AccountState{}),
          gallery_state(store_, Field::GalleryStateValue, "gallery_state", GalleryState{}),
          video_export_overlay_state(store_,
                                     Field::VideoExportOverlayStateValue,
                                     "video_export_overlay_state",
                                     VideoExportOverlayState{}),
          export_progress_state(store_,
                                Field::ExportProgressStateValue,
                                "export_progress_state",
                                ExportProgressState{}),
          mesh2splat_state(store_, Field::Mesh2SplatStateValue, "mesh2splat_state", TaskProgressState{}),
          splat_simplify_state(store_,
                               Field::SplatSimplifyStateValue,
                               "splat_simplify_state",
                               TaskProgressState{}),
          camera_selection_state(store_,
                                 Field::CameraSelectionStateValue,
                                 "camera_selection_state",
                                 TaskProgressState{}),
          scripts_generation(store_, Field::ScriptsGeneration, "scripts_generation", 0),
          language_generation(store_, Field::LanguageGeneration, "language_generation", 0),
          render_settings_generation(store_, Field::RenderSettingsGeneration, "render_settings_generation", 0),
          scene_upscaler_generation(store_, Field::SceneUpscalerGeneration, "scene_upscaler_generation", 0),
          viewport_toolbar_generation(store_, Field::ViewportToolbarGeneration, "viewport_toolbar_generation", 0),
          depth_window_draw_generation(store_, Field::DepthWindowDrawGeneration, "depth_window_draw_generation", 0),
          depth_window_draw_commit(store_, Field::DepthWindowDrawCommitValue, "depth_window_draw_commit", AppStore::DepthWindowDrawCommit{}),
          viewer_backend(store_, Field::ViewerBackendValue, "viewer_backend", std::nullopt),
          viewport_focus_generation(store_, Field::ViewportFocusGeneration, "viewport_focus_generation", 0),
          align_state_generation(store_, Field::AlignStateGeneration, "align_state_generation", 0),
          scale_distance_state_generation(store_, Field::ScaleDistanceStateGeneration, "scale_distance_state_generation", 0),
          vr_state(store_, Field::VrStateValue, "vr_state", VrState{}),
          slam_progress_state(store_, Field::SlamProgressStateValue, "slam_progress_state", SlamProgressState{}) {}

    AppStore& app_store() {
        // Subscription tokens can outlive static destruction across module boundaries.
        static AppStore* const instance = new AppStore;
        return *instance;
    }

    void publish_align_state_generation() {
        auto& signal = app_store().align_state_generation;
        signal.set(signal.get() + 1);
    }

    void publish_scale_distance_state_generation() {
        auto& signal = app_store().scale_distance_state_generation;
        signal.set(signal.get() + 1);
    }

    void publish_language_generation() {
        auto& signal = app_store().language_generation;
        signal.set(signal.get() + 1);
    }

    void publish_viewport_toolbar_generation() {
        auto& signal = app_store().viewport_toolbar_generation;
        signal.set(signal.get() + 1);
    }

    void publish_depth_window_draw_commit(ViewId view, float scale_x, float scale_y) {
        auto& generation = app_store().depth_window_draw_generation;
        const auto next_generation = generation.get() + 1;
        generation.set(next_generation);
        app_store().depth_window_draw_commit.set(AppStore::DepthWindowDrawCommit{
            .generation = next_generation,
            .view = view,
            .scale_x = scale_x,
            .scale_y = scale_y,
        });
    }

    void setSlamProgressState(const void* owner, AppStore::SlamProgressState state) {
        {
            std::lock_guard lock(slamProgressOwnerMutex());
            slamProgressOwner() = owner;
        }
        app_store().slam_progress_state.set(std::move(state));
    }

    void clearSlamProgressState(const void* owner) {
        bool should_clear = false;
        {
            std::lock_guard lock(slamProgressOwnerMutex());
            if (owner == nullptr || slamProgressOwner() == owner) {
                slamProgressOwner() = nullptr;
                should_clear = true;
            }
        }
        if (should_clear)
            app_store().slam_progress_state.set(AppStore::SlamProgressState{});
    }

} // namespace lfs::vis
