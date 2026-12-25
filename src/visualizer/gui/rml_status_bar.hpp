/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/reactive/store.hpp"
#include "core/training_backend.hpp"
#include "gui/error_surface_types.hpp"
#include "gui/gpu_memory_query.hpp"
#include "gui/panel_registry.hpp"
#include "gui/rmlui/rml_tooltip.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "gui/status_bar_mining.hpp"
#include "rendering/scene_upscaler_registry.hpp"
#include "rendering/viewer_backend.hpp"
#include "visualizer/rendering/rendering_types.hpp"
#include "visualizer/visualizer.hpp"
#include <RmlUi/Core/DataModelHandle.h>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace Rml {
    class Context;
    class ElementDocument;
    class Element;
    class EventListener;
} // namespace Rml

namespace lfs::vis {
    struct Theme;
    class VisualizerImpl;
} // namespace lfs::vis
namespace lfs::vis::gui {

    [[nodiscard]] LFS_VIS_API std::string trainingBackendStatusLabel(
        std::optional<lfs::core::param::RasterBackendId> active_backend,
        std::string_view stored_backend);

    class RmlStatusBarTestAccess;

    // Thread-safe one-line transient status (ErrorBus StatusOnly surface).
    // post() from any thread overwrites and restarts the timer; snapshot() copies
    // under the mutex for the UI-thread refresh and self-clears after kDuration.
    struct LFS_VIS_API StatusMessageState {
        static constexpr std::chrono::milliseconds kDuration{5000};
        static constexpr float kFadeMs = 500.0f;

        void post(std::string text, ErrorNoticeLevel level);

        struct Snapshot {
            bool visible = false;
            std::string text;
            ErrorNoticeLevel level = ErrorNoticeLevel::Info;
            float alpha = 0.0f;
        };
        [[nodiscard]] Snapshot snapshot(std::chrono::steady_clock::time_point now);

    private:
        std::mutex mutex_;
        std::string text_;
        ErrorNoticeLevel level_ = ErrorNoticeLevel::Info;
        std::chrono::steady_clock::time_point posted_at_{};
        bool has_message_ = false;
    };

    class GpuPreparationIndicator {
    public:
        using Clock = std::chrono::steady_clock;

        bool update(Clock::time_point now, bool pending, bool preempted) {
            if (!pending) {
                observed_at_.reset();
                deadline_.reset();
                return false;
            }
            if (!observed_at_)
                observed_at_ = now;
            const auto reveal = *observed_at_ + std::chrono::milliseconds{500};
            const bool elapsed = now >= reveal;
            deadline_ = elapsed ? std::nullopt : std::optional{reveal};
            return elapsed && !preempted;
        }

        [[nodiscard]] std::optional<Clock::time_point> deadline() const { return deadline_; }

    private:
        std::optional<Clock::time_point> observed_at_;
        std::optional<Clock::time_point> deadline_;
    };

    class RmlStatusBar {
    public:
        void init(RmlUIManager* mgr, bool safe_mode,
                  std::function<RuntimeServiceStatus()> mcp_status_provider);
        // Thread-safe one-line transient status text (ErrorBus StatusOnly
        // surface). Picked up by the next periodic content refresh; auto-clears.
        void clearTooltip() {
            pointer_inside_ = false;
            updateHoverTooltip();
        }
        void postStatusMessage(std::string text, ErrorNoticeLevel level);
        void shutdown();
        void reloadResources();
        void pollGpuMemoryQuery(std::chrono::steady_clock::time_point now, const VisualizerImpl* viewer);
        void render(const PanelDrawContext& ctx, float x, float y, float w, float h,
                    int screen_w, int screen_h);
        [[nodiscard]] LFS_VIS_API bool animationFrameDue(
            std::chrono::steady_clock::time_point now) const;
        [[nodiscard]] LFS_VIS_API std::optional<double> secondsUntilAnimationFrame(
            std::chrono::steady_clock::time_point now) const;
        LFS_VIS_API void processInput(const PanelInputState& input, float bar_x, float bar_y,
                                      float bar_w, float bar_h);
        [[nodiscard]] LFS_VIS_API float overlayHeight() const;
        [[nodiscard]] LFS_VIS_API bool isOverlayPoint(float local_x, float local_y,
                                                      float bar_w) const;

    private:
        friend class RmlStatusBarTestAccess;
        LFS_VIS_API void updateFpsReservedWidths();
        LFS_VIS_API void positionTooltip(float previous_overlay, float overlay_height, bool place_above);

        struct ProgressBarGeometry {
            float x = 0.0f;
            float y = 0.0f;
            float w = 0.0f;
            float h = 0.0f;
        };

        LFS_VIS_API bool updateContent(const PanelDrawContext& ctx);
        LFS_VIS_API void updateBackendContent();
        LFS_VIS_API void updateBackendContent(std::optional<rendering::ViewerBackend> published_backend);
        LFS_VIS_API bool applyHoverTooltip(int doc_w, int bar_h, int maximum_overlay_height,
                                           bool force_position = false);
        LFS_VIS_API void updateHoverTooltip();
        void updateTooltipScheduling();
        void resetTooltip();
        LFS_VIS_API void updateUpscalerContent(const RenderSettings& settings, SceneUpscalerSelection runtime);
        void selectUpscaler(const std::string& backend_id, const std::optional<std::string>& preset_id = std::nullopt);
        bool updateTheme();
        bool layoutFits(float reserve_px) const;
        LFS_VIS_API void fitToAvailableWidth(bool allow_expand);
        LFS_VIS_API void applyFitLevel(int level);
        void queueCachedContext(float x, float y, float w_px, float h_px,
                                int screen_w, int screen_h,
                                int render_w, int render_h,
                                bool refresh_cache);
        LFS_VIS_API void trackContextFrame(float window_x, float window_y);
        void trackRenderedContextFrame(float bar_x, float bar_y, float overlay_height) {
            trackContextFrame(bar_x, bar_y - overlay_height);
        }
        void setModelString(const char* name, std::string& field, std::string value);
        void setModelBool(const char* name, bool& field, bool value);
        void setProgressMarkersRml(std::string value);
        void setProgressWallRml(std::string value);
        void setProgressDebrisRml(std::string value);
        void updateMiningScene(float progress, std::chrono::steady_clock::time_point now,
                               bool paused);
        std::optional<ProgressBarGeometry> progressBarGeometry() const;
        void resetSaveStepInteraction();
        std::optional<size_t> hitSaveStep(float local_x, float local_y,
                                          const ProgressBarGeometry& geom,
                                          const std::vector<size_t>& save_steps,
                                          int total_iterations) const;
        size_t saveStepFromProgressX(float local_x, const ProgressBarGeometry& geom,
                                     int current_iteration, int total_iterations) const;
        void handleSaveStepInteraction(const PanelInputState& input, float local_x, float local_y);
        void commitSaveStepEdit();
        void removeSaveStep(size_t step);
        void clearSaveStepHover();
        void attachElementListeners();
        LFS_VIS_API void bindReactiveStore();
        void markModelDirty();

        RmlUIManager* rml_manager_ = nullptr;
        Rml::Context* rml_context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;
        bool document_registered_ = false;
        RmlTooltipController tooltip_;
        Rml::Element* tooltip_target_ = nullptr;
        std::string tooltip_text_;
        struct BackendStatusStamp {
            std::optional<rendering::ViewerBackend> published_backend;
            int configured;
            int tensor;
            uint64_t language;
            bool gpu_restart_required;
            bool operator==(const BackendStatusStamp&) const = default;
        };
        std::optional<BackendStatusStamp> backend_status_stamp_;
        std::string renderer_gpu_name_;
        std::string tensor_gpu_name_;
        float tooltip_overlay_height_ = 0.0f;
        float tooltip_max_overlay_height_ = 0.0f;
        int last_mouse_x_ = 0;
        int last_mouse_bar_y_ = 0;
        int last_mouse_modifiers_ = 0;
        bool pointer_inside_ = false;
        Rml::DataModelHandle model_handle_;
        Rml::EventListener* git_commit_listener_ = nullptr;
        Rml::EventListener* gpu_icon_listener_ = nullptr;
        Rml::EventListener* mcp_toggle_listener_ = nullptr;
        Rml::EventListener* mcp_power_listener_ = nullptr;
        Rml::EventListener* mcp_preferences_listener_ = nullptr;
        Rml::EventListener* input_device_listener_ = nullptr;

        std::size_t last_theme_signature_ = 0;
        bool has_theme_signature_ = false;
        std::string base_rcss_;

        struct SpeedOverlayState {
            float wasd_speed = 0.0f;
            float zoom_speed = 0.0f;
            std::chrono::steady_clock::time_point wasd_start;
            std::chrono::steady_clock::time_point zoom_start;
            bool wasd_visible = false;
            bool zoom_visible = false;
            static constexpr auto DURATION = std::chrono::milliseconds(3000);
            static constexpr float FADE_MS = 500.0f;

            void showWasd(float speed);
            void showZoom(float speed);
            std::pair<float, float> getWasd() const;
            std::pair<float, float> getZoom() const;
        };

        SpeedOverlayState speed_state_;
        bool speed_events_initialized_ = false;

        struct SaveStepInteractionState {
            bool dragging = false;
            bool adding = false;
            size_t original_step = 0;
            size_t preview_step = 0;
            size_t hover_step = 0;
        };

        SaveStepInteractionState save_step_interaction_;

        struct MiningSceneState {
            float bar_dp = -1.0f;
            int block_count = -1;
            int current_block = -1;
            int crack_stage = -1;
            std::vector<mining::MiningParticle> particles;
            std::chrono::steady_clock::time_point last_step{};
            std::chrono::steady_clock::time_point pause_started{};
            int prev_pause_ms = -1;
            bool strike_was_active = false;
            uint32_t strike_seed = 0;
        };
        MiningSceneState mining_scene_;
        std::string mining_wall_rml_;
        std::string mining_debris_rml_;
        std::chrono::steady_clock::time_point progress_style_checked_at_{};

        struct ModelState {
            bool safe_mode = false;
            std::string safe_mode_text;
            std::string mode_text;
            std::string mode_color;
            bool show_progress = false;
            bool progress_interactive = false;
            bool progress_miner = false;
            bool progress_tessle = false;
            std::string tessle_left = "0dp";
            std::string tessle_sprite = "../icon/tessle/open.png";
            bool miner_raised = false;
            bool miner_step_a = false;
            bool miner_strike = false;
            bool miner_step_b = false;
            bool miner_smoke_1 = false;
            bool miner_smoke_2 = false;
            bool miner_smoke_3 = false;
            bool miner_smoke_4 = false;
            bool miner_smoke_5 = false;
            bool miner_smoke_6 = false;
            std::string progress_width = "0%";
            std::string progress_text_left = "0dp";
            std::string progress_text;
            std::string progress_markers_rml;
            bool show_step_metric = false;
            std::string step_label;
            std::string step_value;
            bool show_loss_metric = false;
            std::string loss_label;
            std::string loss_value;
            bool show_eval_metrics = false;
            std::string eval_metrics_value;
            bool show_gaussians_metric = false;
            std::string gaussians_label;
            std::string gaussians_value;
            bool show_time_metric = false;
            std::string time_value;
            bool show_eta = false;
            std::string eta_label;
            std::string eta_value;
            bool show_splats = false;
            std::string splat_text;
            std::string splat_color;
            bool show_split = false;
            std::string split_mode;
            std::string split_mode_color;
            std::string split_detail;
            bool show_wasd = false;
            std::string wasd_text;
            std::string wasd_color;
            std::string wasd_sep_color;
            bool show_zoom = false;
            std::string zoom_text;
            std::string zoom_color;
            std::string zoom_sep_color;
            std::string lfs_mem_text;
            std::string lfs_mem_color;
            bool show_lfs_memory = true;
            bool show_gpu_model = false;
            bool gpu_panel_active = false;
            std::string input_device = "mouse";
            std::string input_device_tooltip;
            std::string gpu_model_text;
            std::string gpu_mem_text;
            std::string gpu_mem_color;
            std::string fps_value;
            std::string fps_view_value;
            std::string fps_ui_label;
            std::string fps_view_label;
            std::string fps_color;
            std::string fps_label;
            std::string renderer_label, renderer_value, renderer_tooltip;
            std::string tensor_label, tensor_value, tensor_tooltip;
            bool gpu_restart_required = false;
            std::string gpu_restart_text, gpu_restart_tooltip;
            std::string upscaler_label, upscaler_value, upscaler_tooltip, upscaler_menu;
            bool upscaler_menu_expanded = false;
            bool preview_reduced = false;
            std::string preview_reduced_text;
            std::string git_commit;
            bool mcp_details_expanded = false;
            std::string mcp_summary;
            std::string mcp_details;
            std::string mcp_tooltip;
            std::string mcp_color;
            std::string mcp_preferences_label;
            bool mcp_server_enabled = false;
            std::string mcp_toggle_label;
            std::string mcp_total_text;
            std::string mcp_success_text;
            std::string mcp_error_text;
            bool show_status_message = false;
            bool show_gpu_preparation = false;
            bool show_training_preparation = false;
            std::string status_message_text;
            std::string status_message_color;
        };

        ModelState model_;
        SplitViewInfo split_info_cache_;
        std::uint64_t split_info_generation_ = 0;
        std::function<RuntimeServiceStatus()> mcp_status_provider_;
        StatusMessageState status_message_;
        GpuPreparationIndicator gpu_preparation_indicator_;
        GpuMemoryInfo cached_gpu_mem_;
        std::future<GpuMemoryInfo> pending_gpu_mem_;
        std::chrono::steady_clock::time_point next_refresh_at_{};
        std::chrono::steady_clock::time_point next_gpu_refresh_at_{};
        std::atomic_bool external_model_dirty_{false};
        bool model_dirty_ = true;
        bool model_animation_active_ = false;
        bool rml_animation_active_ = false;
        bool animation_active_ = false;
        bool training_progress_active_ = false;
        std::uint64_t last_slam_session_id_ = 0;
        std::vector<lfs::core::reactive::SubscriptionToken> subscriptions_;
        int fit_level_ = 0;
        float last_dp_ratio_ = 0.0f;
        uint32_t section_signature_ = 0;
        uint32_t last_section_signature_ = 0;
        std::string last_lfs_mem_title_;
        std::string last_gpu_mem_title_;
        int last_render_w_ = 0;
        int last_render_h_ = 0;
        int last_document_h_ = 0;
        CachedUiContextRender direct_cache_;
        static constexpr int kMaxFitLevel = 9;
        static constexpr auto kIdleRefreshInterval = std::chrono::milliseconds(200);
        static constexpr auto kBusyRefreshInterval = std::chrono::milliseconds(100);
        static constexpr auto kAnimatedRefreshInterval = std::chrono::milliseconds(16);
        static constexpr auto kGpuRefreshInterval = std::chrono::milliseconds(500);
    };

} // namespace lfs::vis::gui
