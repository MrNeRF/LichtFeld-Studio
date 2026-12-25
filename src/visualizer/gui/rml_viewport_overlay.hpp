/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include "gui/object_transport.hpp"
#include "gui/rmlui/rml_tooltip.hpp"
#include "gui/rmlui/rmlui_manager.hpp"
#include "gui/vram_hud_overlay.hpp"
#include "visualizer/app_store.hpp"

#include <RmlUi/Core/DataModelHandle.h>
#include <RmlUi/Core/EventListener.h>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <glm/glm.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace Rml {
    class Context;
    class ElementDocument;
    class Element;
} // namespace Rml

namespace lfs::vis {
    class SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
    struct Theme;
    class RmlViewportInputRoutingTest;
} // namespace lfs::vis
namespace lfs::vis::gui {

    class SequencerUIManager;
    struct PanelInputState;

    // Frame-level blockers captured by GuiManager before underlay routing.
    // The original event stream remains available for still-owned releases.
    struct ViewportOverlayInputBlockers {
        bool startup = false;
        bool progress = false;
        bool modal = false;
        bool pending_modal = false;
        bool context_menu = false;
        bool menu_pointer = false;
        bool floating_panel = false;
        bool area_chrome = false;

        [[nodiscard]] bool blocksInput() const {
            return startup || progress || modal || pending_modal || context_menu || menu_pointer || floating_panel || area_chrome;
        }
    };

    class LFS_VIS_API RmlViewportOverlay {
    public:
        struct GTMetricsOverlayState {
            bool visible = false;
            float x = 16.0f;
            float y = 16.0f;
            std::string psnr_text;
            bool show_ssim = false;
            std::string ssim_text;
            lfs::vis::AppStore::CameraMetricsStatus metrics_status =
                lfs::vis::AppStore::CameraMetricsStatus::Available;
        };

        struct SplitDividerOverlayState {
            bool visible = false;
            float x = 0.0f;
            float y = 0.0f;
            float width = 0.0f;
            float height = 0.0f;
            std::string left_name;
            std::string right_name;
            float left_name_right = 0.0f;
            float right_name_right = 0.0f;
            float name_bottom = 0.0f;
            float name_max_width = 0.0f;
        };

        struct LodStatsOverlayState {
            bool visible = false;
            float x = 52.0f;
            float y = 54.0f;
            std::string status_text;
            std::string selected_text;
            std::string budget_text;
            std::string model_text;
            std::string tree_text;
            std::string traversal_text;
            std::string stop_text;
            std::string chunks_text;
            std::string cache_text;
            std::string selector_text;
            std::string pixel_text;
            std::string render_text;
            std::string foveation_text;
            std::string hash_text;
        };

        struct ProjectDragOverlayState {
            bool visible = false;
            bool gallery_scene = false;
            std::string label;
        };

        using VramHudOverlayState = VramHudOverlay::State;

        RmlViewportOverlay();
        ~RmlViewportOverlay();
        RmlViewportOverlay(const RmlViewportOverlay&) = delete;
        RmlViewportOverlay& operator=(const RmlViewportOverlay&) = delete;

        void init(RmlUIManager* mgr);
        void shutdown();
        void setViewportBounds(glm::vec2 pos, glm::vec2 size, glm::vec2 screen_origin);
        void setToolbarBounds(float x, float width, float inset);
        void setSplitViewLayout(bool split);
        void setSourceTransport(SequencerUIManager& manager, std::optional<PlySourceTransport> state);
        // Python may request the next sync from inside a sync; that request survives it.
        void requestDocumentSync() { document_sync_requested_ = true; }
        void setSideDocks(bool left_visible, bool left_collapsed, bool right_visible, bool right_collapsed);
        void setSplitDividerOverlay(SplitDividerOverlayState state);
        void setGTMetricsOverlay(GTMetricsOverlayState state);
        void setLodStatsOverlay(LodStatsOverlayState state);
        void setProjectDragOverlay(ProjectDragOverlayState state);
        void setVramHudOverlay(VramHudOverlayState state);
        void reloadResources();
        void render();
        void renderCached();
        void renderFrostedGlass();
        // Shared production routing boundary: input is the original frame,
        // never a masked copy with sentinel coordinates or removed events.
        void processInput(const PanelInputState& input,
                          const ViewportOverlayInputBlockers& blockers = {},
                          std::function<bool(float, float)> pointer_blocker = {});
        void processInput(const PanelInputState& input, std::function<bool(float, float)> pointer_blocker) {
            processInput(input, {}, std::move(pointer_blocker));
        }

        bool wantsInput() const { return wants_input_; }
        // Cursor of the hovered overlay element. RmlUi's own cursor request is set
        // while SDL events are dispatched, before the frame resets it.
        [[nodiscard]] RmlCursorRequest cursorRequest() const { return cursor_request_; }
        [[nodiscard]] bool needsAnimationFrame() const {
            return render_needed_ || document_sync_dirty_ || animation_active_ || tooltip_.revealDue() ||
                   toolbar_drag_active_ ||
                   (vram_hud_ && vram_hud_->needsAnimationFrame());
        }
        // Next finite RmlUi or passive document-hook deadline in seconds.
        // Continuous RmlUi demand is reported by needsAnimationFrame().
        [[nodiscard]] std::optional<double> nextScheduledUpdateDelay() const;
        [[nodiscard]] bool blocksPointer(double screen_x, double screen_y) const;
        // Height in physical pixels reserved by the active shared top bar in a
        // split view so that the axis gizmos and the vertical tool rail sit
        // cleanly below it.
        [[nodiscard]] float splitTopBarClearance() const noexcept {
            return split_view_layout_ ? split_top_bar_clearance_ : 0.0f;
        }
        // Effective top clearance shared by split-divider rendering, overlap
        // measurement, and pointer hit-testing.
        [[nodiscard]] float effectiveSplitDividerClearance() const noexcept {
            return split_divider_overlay_.visible
                       ? std::max(split_divider_toolbar_clearance_, splitTopBarClearance())
                       : 0.0f;
        }

    private:
        struct SourceTransportListener final : Rml::EventListener {
            RmlViewportOverlay* owner = nullptr;
            void ProcessEvent(Rml::Event& event) override;
        } source_transport_listener_;
        SequencerUIManager* source_transport_manager_ = nullptr;
        std::optional<PlySourceTransport> source_transport_;
        bool syncing_source_transport_ = false;
        void updateSourceTransport();

        void syncGamepadIndicator();
        friend class ViewportDepthLayoutTestAccess;
        friend class VramHudHeaderClickTest;
        friend class lfs::vis::SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
        struct ToolbarDragListener final : Rml::EventListener {
            RmlViewportOverlay* owner = nullptr;
            void ProcessEvent(Rml::Event& event) override;
        };

        struct SideDockListener final : Rml::EventListener {
            void ProcessEvent(Rml::Event& event) override;
        } side_dock_listener_;
        void applySideDocks();
        std::uint64_t dock_label_language_generation_ = 0;
        bool left_dock_available_ = false;
        bool left_dock_collapsed_ = false;
        bool right_dock_available_ = false;
        bool right_dock_collapsed_ = false;

        bool updateTheme();
        void cacheBodyTemplate();
        void ensureBodyDataModelBound(Rml::Element* body);
        bool shouldRunDocumentHooks(bool force, bool prepend) const;
        bool shouldRunAnyDocumentHooks(bool force) const;
        void markDocumentSyncDirty();
        bool syncBuiltinDocument(bool force);
        bool updateToolbarRoots();
        bool updateToolbarRailLayout();
        bool updateViewportOverlayPanelLayout();
        bool updateSelectionPanelLayout(bool bars_moved);
        bool applyToolbarPosition();
        void attachToolbarDragListeners();
        void resetToolbarDragListeners();
        void onToolbarDrag(Rml::Event& event);
        [[nodiscard]] float toolbarFreeGap(float toolbar_height) const;
        [[nodiscard]] float toolbarFreeTop(float toolbar_height) const;
        [[nodiscard]] float toolbarFreeTravel(float toolbar_height) const;
        void updateViewportContentClasses(float dp_ratio);
        void bindReactiveStore();
        void refreshGTMetricsOverlayFromStore();
        void applySplitDividerOverlay();
        void updateSplitDividerToolbarClearance();
        void applyGTMetricsOverlay();
        void applyLodStatsOverlay();
        void applyProjectDragOverlay();
        void syncNodePreviewBanner();
        bool applyFrameTooltip();
        void queueCachedContext(bool refresh_cache);
        enum class RenderReason : std::uint32_t {
            Initial = 1u << 0,
            Reload = 1u << 1,
            DocumentSync = 1u << 2,
            DocumentHook = 1u << 3,
            ViewportResize = 1u << 4,
            ToolbarLayout = 1u << 5,
            SplitDivider = 1u << 6,
            GTMetrics = 1u << 7,
            VramHud = 1u << 8,
            DataModelBinding = 1u << 9,
            PointerHover = 1u << 10,
            PointerButton = 1u << 11,
            PointerWheel = 1u << 12,
            PointerDrag = 1u << 13,
            Keyboard = 1u << 14,
            LodStats = 1u << 15,
            PerfHud = 1u << 17,
            ProjectDrag = 1u << 18,
            ThemePresentation = 1u << 19,
            Tooltip = 1u << 20,
        };
        void markRenderNeeded(RenderReason reason);
        [[nodiscard]] std::string renderReasonSources() const;

        friend class lfs::vis::RmlViewportInputRoutingTest;

        RmlUIManager* rml_manager_ = nullptr;
        Rml::Context* rml_context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;
        Rml::Element* body_el_ = nullptr;
        bool gamepad_indicator_visible_ = false;

        glm::vec2 vp_pos_{0, 0};
        glm::vec2 vp_size_{0, 0};
        glm::vec2 screen_origin_{0, 0};
        // A collapsed layout leaves the live Rml context at its previous size.
        // Its outstanding releases still use that last valid window origin.
        std::optional<glm::vec2> last_valid_input_origin_;
        float toolbar_x_ = 0.0f;
        float toolbar_inset_ = 0.0f;
        float toolbar_width_ = 0.0f;
        float applied_toolbar_x_ = 0.0f;
        float applied_toolbar_width_ = -1.0f;
        bool split_view_layout_ = false;
        bool toolbar_roots_dirty_ = true;
        bool toolbar_rail_layout_dirty_ = true;
        float split_top_bar_clearance_ = 0.0f;
        float applied_toolbar_top_clearance_ = -1.0f;
        float last_toolbar_dpi_ = 0.0f;
        bool toolbar_position_preference_dirty_ = true;
        std::string viewport_toolbar_position_ = "centered";
        std::string applied_viewport_toolbar_position_;
        std::string applied_node_preview_banner_;
        float viewport_toolbar_free_y_ = 0.5f;
        float applied_toolbar_top_ = std::numeric_limits<float>::quiet_NaN();
        Rml::Element* toolbar_drag_handle_ = nullptr;
        ToolbarDragListener toolbar_drag_listener_;
        bool toolbar_drag_active_ = false;
        bool applied_toolbar_drag_active_ = false;
        bool toolbar_drag_moved_ = false;
        float toolbar_drag_start_top_ = 0.0f;
        float toolbar_drag_start_mouse_y_ = 0.0f;
        std::size_t last_theme_signature_ = 0;
        bool has_theme_signature_ = false;
        std::string viewport_chrome_style_ = "translucent";
        std::string base_rcss_;
        std::string body_template_rml_;
        bool wants_input_ = false;
        // Per-button DOWN delivery to this RmlUi context; the matching UP is owed
        // wherever it lands. Persist across frames; clear the whole array only on
        // context destruction (rml_pointer_dispatch.hpp).
        bool pointer_down_delivered_[3] = {};
        bool doc_registered_ = false;
        bool render_needed_ = true;
        std::uint32_t render_reason_bits_ = static_cast<std::uint32_t>(RenderReason::Initial);
        bool document_sync_dirty_ = true;
        bool document_sync_requested_ = false;
        bool data_model_binding_dirty_ = true;
        bool animation_active_ = false;
        double next_update_delay_ = std::numeric_limits<double>::infinity();
        bool hovered_interactive_ = false;
        bool overlay_owns_pointer_drag_ = false;
        RmlCursorRequest cursor_request_{};
        Rml::Element* last_hover_element_ = nullptr;
        bool mouse_pos_valid_ = false;
        int last_mouse_x_ = 0;
        int last_mouse_y_ = 0;
        int last_render_w_ = 0;
        int last_render_h_ = 0;
        CachedUiContextRender direct_cache_;
        SplitDividerOverlayState split_divider_overlay_;
        float split_divider_toolbar_clearance_ = 0.0f;
        GTMetricsOverlayState gt_metrics_overlay_;
        LodStatsOverlayState lod_stats_overlay_;
        ProjectDragOverlayState project_drag_overlay_;
        lfs::vis::AppStore::GTMetricsOverlayConfig gt_metrics_config_;
        std::optional<lfs::vis::AppStore::CameraMetrics> camera_metrics_;
        lfs::core::reactive::SubscriptionToken gt_metrics_config_subscription_;
        lfs::core::reactive::SubscriptionToken camera_metrics_subscription_;
        std::vector<lfs::core::reactive::SubscriptionToken> document_sync_subscriptions_;
        std::unique_ptr<VramHudOverlay> vram_hud_;
        RmlTooltipController tooltip_;
        std::chrono::steady_clock::time_point last_document_hook_run_{};
        static constexpr auto kDocumentHookPollInterval = std::chrono::milliseconds(100);
    };

} // namespace lfs::vis::gui
