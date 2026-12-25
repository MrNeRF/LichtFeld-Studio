/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include "rendering/view_source.hpp"

#include "core/export.hpp"
#include "core/reactive/observable.hpp"
#include "core/reactive/store.hpp"
#include "rendering/rendering_types.hpp"
#include "rendering/viewer_backend.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lfs::diagnostics {
    struct VramProfilerSnapshot;
} // namespace lfs::diagnostics

namespace lfs::vis {

    class LFS_VIS_API AppStore {
    public:
        enum class CameraMetricsStatus : std::uint8_t {
            Available,
            NeedsInitializedTrainingSession,
            CalculationFailed
        };

        struct LFS_VIS_API CameraMetrics {
            int camera_id = -1;
            int iteration = -1;
            float psnr = 0.0f;
            std::optional<float> ssim;
            bool used_mask = false;
            CameraMetricsStatus status = CameraMetricsStatus::Available;

            [[nodiscard]] static CameraMetrics unavailable(
                const int camera_id,
                const int iteration,
                const bool training_session_initialized) {
                CameraMetrics result;
                result.camera_id = camera_id;
                result.iteration = iteration;
                result.status = training_session_initialized
                                    ? CameraMetricsStatus::CalculationFailed
                                    : CameraMetricsStatus::NeedsInitializedTrainingSession;
                return result;
            }

            bool operator==(const CameraMetrics&) const = default;
        };

        struct LFS_VIS_API GTMetricsOverlayConfig {
            bool visible = false;
            float x = 16.0f;
            float y = 16.0f;
            bool show_ssim = false;
            int current_camera_id = -1;
            CameraMetricsStatus metrics_status = CameraMetricsStatus::Available;

            [[nodiscard]] bool operator==(const GTMetricsOverlayConfig& other) const noexcept {
                return visible == other.visible &&
                       std::abs(x - other.x) <= 0.5f &&
                       std::abs(y - other.y) <= 0.5f &&
                       show_ssim == other.show_ssim &&
                       current_camera_id == other.current_camera_id &&
                       metrics_status == other.metrics_status;
            }
        };

        struct LFS_VIS_API PerfHudSnapshot {
            std::size_t vram_process_bytes = 0;
            std::size_t vram_used_bytes = 0;
            std::size_t vram_total_bytes = 0;
            std::size_t ram_process_bytes = 0;
            std::size_t ram_used_bytes = 0;
            std::size_t ram_total_bytes = 0;
            float gpu_utilization_percent = -1.0f;
            float process_cpu_percent = -1.0f;
            std::vector<float> per_core_cpu_percent;
            float rate = 0.0f;
            float ui_fps = 0.0f;
            bool gpu_utilization_valid = false;
            bool cpu_valid = false;
            bool ledger_valid = false; // false when profiler off → badge unknown (not GAP)
            bool ledger_closed = false;
            bool ledger_over = false;
        };

        struct LFS_VIS_API PerfHud {
            bool visible = false;
            bool expanded = true;
            std::shared_ptr<const PerfHudSnapshot> snapshot;

            [[nodiscard]] bool operator==(const PerfHud& other) const noexcept {
                return visible == other.visible && expanded == other.expanded &&
                       snapshot == other.snapshot;
            }
        };

        struct LFS_VIS_API VrState {
            bool available = false; // OpenXR runtime and headset ready; VR can be entered
            bool active = false;
            std::string status_key = "vr.status_off"; // localized with status_detail when shown
            std::string status_detail;

            bool operator==(const VrState&) const = default;
        };

        struct LFS_VIS_API ImportOverlayState {
            bool active = false;
            bool cancellable = false;
            bool show_completion = false;
            float progress = 0.0f;
            std::string stage;
            std::string dataset_type;
            std::string path;
            bool success = false;
            std::string error;
            std::uint64_t num_images = 0;
            std::uint64_t num_points = 0;
            float seconds_since_completion = 0.0f;

            bool operator==(const ImportOverlayState&) const = default;
        };

        struct LFS_VIS_API AccountState {
            bool signed_in = false;
            bool authorized = false;
            bool linking = false;
            bool disconnecting = false;
            bool membership_required = false;
            std::string error;
            std::string label;
            std::string email;
            std::string connected_since;
            std::string display_name;
            std::string tier;
            std::string tooltip;

            bool operator==(const AccountState&) const = default;
        };

        struct LFS_VIS_API GalleryState {
            bool signed_in = false;
            bool relink_required = false;
            int active_uploads = 0;
            int active_downloads = 0;
            int paused = 0;
            int attention = 0;
            int percent = -1;
            std::string label;
            std::string detail;
            std::string tooltip;
            std::string tone{"idle"};
            std::uint64_t epoch = 0;

            bool operator==(const GalleryState&) const = default;
        };

        struct LFS_VIS_API VideoExportOverlayState {
            bool active = false;
            float progress = 0.0f;
            int current_frame = 0;
            int total_frames = 0;
            std::string stage;

            bool operator==(const VideoExportOverlayState&) const = default;
        };

        struct LFS_VIS_API ExportProgressState {
            bool active = false;
            float progress = 0.0f;
            std::string stage;
            std::string outcome{"idle"};
            std::string format;
            std::string error;
            std::string warning;
            std::string path;

            [[nodiscard]] bool operator==(const ExportProgressState& other) const noexcept {
                return active == other.active &&
                       std::abs(progress - other.progress) <= 0.0005f &&
                       stage == other.stage &&
                       outcome == other.outcome &&
                       format == other.format &&
                       error == other.error &&
                       warning == other.warning &&
                       path == other.path;
            }
        };

        struct LFS_VIS_API TaskProgressState {
            std::uint64_t handle = 0;
            bool active = false;
            float progress = 0.0f;
            std::string stage;
            std::string error;
            std::string source_name;
            std::string output_name;

            [[nodiscard]] bool operator==(const TaskProgressState& other) const noexcept {
                return handle == other.handle &&
                       active == other.active &&
                       std::abs(progress - other.progress) <= 0.0005f &&
                       stage == other.stage &&
                       error == other.error &&
                       source_name == other.source_name &&
                       output_name == other.output_name;
            }
        };

        struct DepthWindowDrawCommit {
            std::uint64_t generation = 0;
            ViewId view = kNoView;
            float scale_x = 0.35f;
            float scale_y = 0.35f;

            [[nodiscard]] bool operator==(const DepthWindowDrawCommit&) const = default;
        };

        enum class SlamStatusPhase : std::uint8_t {
            Idle = 0,
            Opening = 1,
            Initializing = 2,
            Tracking = 3,
            LoopClosure = 4,
            Refining = 5,
            Colorizing = 6,
            Finished = 7,
            Stopped = 8,
            Error = 9,
        };

        struct LFS_VIS_API SlamProgressState {
            bool active = false;
            bool running = false;
            bool paused = false;
            SlamStatusPhase phase = SlamStatusPhase::Idle;
            std::string state_label;
            std::string root_uuid;
            float progress = 0.0f;
            std::size_t frames = 0;
            std::size_t tracked_frames = 0;
            std::size_t keyframes = 0;
            std::size_t map_points = 0;
            std::size_t loop_closures = 0;
            std::size_t active_video_index = 0;
            std::size_t video_count = 1;
            double timestamp = 0.0;
            double duration = 0.0;
            double reprojection_median_px = 0.0;
            double lidar_rmse_m = 0.0;
            float elapsed_seconds = 0.0f;
            float estimated_remaining_seconds = -1.0f;
            std::int64_t updated_at_ns = 0;
            std::uint64_t session_id = 0;

            [[nodiscard]] bool operator==(const SlamProgressState& other) const noexcept {
                return active == other.active &&
                       running == other.running &&
                       paused == other.paused &&
                       phase == other.phase &&
                       state_label == other.state_label &&
                       root_uuid == other.root_uuid &&
                       std::abs(progress - other.progress) <= 0.0005f &&
                       frames == other.frames &&
                       tracked_frames == other.tracked_frames &&
                       keyframes == other.keyframes &&
                       map_points == other.map_points &&
                       loop_closures == other.loop_closures &&
                       active_video_index == other.active_video_index &&
                       video_count == other.video_count &&
                       std::abs(timestamp - other.timestamp) <= 0.01 &&
                       std::abs(duration - other.duration) <= 0.01 &&
                       std::abs(reprojection_median_px - other.reprojection_median_px) <= 0.005 &&
                       std::abs(lidar_rmse_m - other.lidar_rmse_m) <= 0.0005 &&
                       std::abs(elapsed_seconds - other.elapsed_seconds) <= 0.05f &&
                       std::abs(estimated_remaining_seconds - other.estimated_remaining_seconds) <= 0.25f &&
                       updated_at_ns == other.updated_at_ns &&
                       session_id == other.session_id;
            }
        };

        enum Field : std::uint32_t {
            Iteration = 1,
            TotalIterations,
            Loss,
            NumGaussians,
            MaxGaussians,
            TrainingRunning,
            TrainingState,
            TrainerLoaded,
            EvalPsnr,
            EvalSsim,
            EvalLpips,
            SceneGeneration,
            StoredSessionGeneration,
            SelectionGeneration,
            ModeText,
            CameraMetricsValue,
            GTMetricsOverlayConfigValue,
            PerfHudValue,
            ActiveTool,
            ActiveSubmode,
            TransformSpaceValue,
            PivotModeValue,
            MultiTransformModeValue,
            ImportOverlayStateValue,
            AccountStateValue,
            VideoExportOverlayStateValue,
            ExportProgressStateValue,
            Mesh2SplatStateValue,
            SplatSimplifyStateValue,
            CameraSelectionStateValue,
            ScriptsGeneration,
            LanguageGeneration,
            RenderSettingsGeneration,
            ViewportToolbarGeneration,
            ViewportFocusGeneration,
            GalleryStateValue,
            DepthWindowDrawGeneration,
            DepthWindowDrawCommitValue,
            ViewerBackendValue,
            SceneUpscalerGeneration,
            AlignStateGeneration,
            ScaleDistanceStateGeneration,
            VrStateValue,
            SlamProgressStateValue,
        };

        AppStore();

        [[nodiscard]] lfs::core::reactive::Store& store() noexcept { return store_; }
        [[nodiscard]] const lfs::core::reactive::Store& store() const noexcept { return store_; }

        lfs::core::reactive::Observable<int> iteration;
        lfs::core::reactive::Observable<int> total_iterations;
        lfs::core::reactive::Observable<float> loss;
        lfs::core::reactive::Observable<std::int64_t> num_gaussians;
        lfs::core::reactive::Observable<std::int64_t> max_gaussians;
        lfs::core::reactive::Observable<bool> training_running;
        lfs::core::reactive::Observable<std::string> training_state;
        lfs::core::reactive::Observable<bool> trainer_loaded;
        lfs::core::reactive::Observable<std::optional<float>> eval_psnr;
        lfs::core::reactive::Observable<std::optional<float>> eval_ssim;
        lfs::core::reactive::Observable<std::optional<float>> eval_lpips;
        lfs::core::reactive::Observable<std::uint64_t> scene_generation;
        lfs::core::reactive::Observable<std::uint64_t> stored_session_generation;
        lfs::core::reactive::Observable<std::uint64_t> selection_generation;
        lfs::core::reactive::Observable<std::string> mode_text;
        lfs::core::reactive::Observable<std::optional<CameraMetrics>> camera_metrics;
        lfs::core::reactive::Observable<GTMetricsOverlayConfig> gt_metrics_overlay_config;
        lfs::core::reactive::Observable<PerfHud> perf_hud;
        lfs::core::reactive::Observable<std::string> active_tool;
        lfs::core::reactive::Observable<std::string> active_submode;
        lfs::core::reactive::Observable<int> transform_space;
        lfs::core::reactive::Observable<int> pivot_mode;
        lfs::core::reactive::Observable<int> multi_transform_mode;
        lfs::core::reactive::Observable<ImportOverlayState> import_overlay_state;
        lfs::core::reactive::Observable<AccountState> account_state;
        lfs::core::reactive::Observable<GalleryState> gallery_state;
        lfs::core::reactive::Observable<VideoExportOverlayState> video_export_overlay_state;
        lfs::core::reactive::Observable<ExportProgressState> export_progress_state;
        lfs::core::reactive::Observable<TaskProgressState> mesh2splat_state;
        lfs::core::reactive::Observable<TaskProgressState> splat_simplify_state;
        lfs::core::reactive::Observable<TaskProgressState> camera_selection_state;
        lfs::core::reactive::Observable<std::uint64_t> scripts_generation;
        lfs::core::reactive::Observable<std::uint64_t> language_generation;
        lfs::core::reactive::Observable<std::uint64_t> render_settings_generation;
        lfs::core::reactive::Observable<std::uint64_t> scene_upscaler_generation;
        lfs::core::reactive::Observable<std::uint64_t> viewport_toolbar_generation;
        lfs::core::reactive::Observable<std::uint64_t> depth_window_draw_generation;
        lfs::core::reactive::Observable<DepthWindowDrawCommit> depth_window_draw_commit;
        // Actual scene API of the published output; empty means no scene frame.
        lfs::core::reactive::Observable<std::optional<lfs::rendering::ViewerBackend>> viewer_backend;
        lfs::core::reactive::Observable<std::uint64_t> viewport_focus_generation;
        lfs::core::reactive::Observable<std::uint64_t> align_state_generation;
        lfs::core::reactive::Observable<std::uint64_t> scale_distance_state_generation;
        lfs::core::reactive::Observable<VrState> vr_state;
        lfs::core::reactive::Observable<SlamProgressState> slam_progress_state;

    private:
        lfs::core::reactive::Store store_;
    };

    LFS_VIS_API AppStore& app_store();
    LFS_VIS_API void publish_align_state_generation();
    LFS_VIS_API void publish_scale_distance_state_generation();
    LFS_VIS_API void publish_language_generation();
    LFS_VIS_API void publish_viewport_toolbar_generation();
    LFS_VIS_API void publish_depth_window_draw_commit(ViewId view, float scale_x, float scale_y);
    LFS_VIS_API void setSlamProgressState(const void* owner, AppStore::SlamProgressState state);
    LFS_VIS_API void clearSlamProgressState(const void* owner);

} // namespace lfs::vis
