/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "gui/rmlui/rml_tooltip.hpp"
#include "gui/rmlui/rmlui_manager.hpp"

#include <RmlUi/Core/DataModelHandle.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <glm/glm.hpp>
#include <string>
#include <vector>

namespace Rml {
    class Context;
    class ElementDocument;
    class Element;
    enum class BoxDirection;
} // namespace Rml

namespace lfs::vis {
    class WindowInputDispatchTest;
    class SidebarInputDispatchTest;
    class SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
    struct Theme;
} // namespace lfs::vis
namespace lfs::vis::gui {

    struct TabSnapshot {
        std::string id;
        std::string label;
        std::string dom_id;
        bool closeable = false;
        bool operator==(const TabSnapshot&) const = default;
    };

    bool syncTabEdges(Rml::Element& rail, Rml::Element& strip, Rml::Element* active, Rml::BoxDirection direction);

    enum class CursorRequest : uint8_t;
    struct PanelInputState;

    struct RightPanelLayout {
        glm::vec2 pos{0, 0};
        glm::vec2 size{0, 0};
        float scene_h = 0;
        float splitter_h = 6.0f;
    };

    class LFS_VIS_API RmlRightPanel {
    public:
        void init(RmlUIManager* mgr);
        void shutdown();

        void processInput(const RightPanelLayout& layout, const PanelInputState& input);
        void reloadResources();
        void render(const RightPanelLayout& layout,
                    const std::vector<TabSnapshot>& tabs,
                    const std::string& active_tab,
                    float screen_x, float screen_y,
                    int screen_w, int screen_h);
        void blurFocus();
        void suspendInput();

        bool wantsInput() const { return wants_input_; }
        bool isResizeInteractionActive() const { return resize_dragging_ || splitter_dragging_ || tab_scroll_dragging_; }
        bool wantsKeyboard() const { return wants_keyboard_; }
        bool needsAnimationFrame() const;
        [[nodiscard]] std::string animationDemandDescription() const;
        CursorRequest getCursorRequest() const;
        [[nodiscard]] float tabStripScroll() const { return tab_scroll_top_; }
        void setTabStripScroll(float value);

        std::function<void(const std::string&)> on_tab_changed;
        std::function<void(const std::string&)> on_tab_closed;
        std::function<void(float, float)> on_splitter_height;
        std::function<void()> on_splitter_end;
        std::function<void(float)> on_resize_width;
        std::function<void()> on_resize_end;

    private:
        friend class RmlRightPanelTestAccess;
        friend class lfs::vis::WindowInputDispatchTest;
        friend class lfs::vis::SidebarInputDispatchTest;
        void bindTabModel();
        bool interceptCategoryInput(const RightPanelLayout& layout, const PanelInputState& input);
        bool inputOccluded(float x, float y) const;
        void updateTabs();
        friend class lfs::vis::SequencerFrameDemandTest_PropagatesPlaybackStreamAndPreviewDemand_Test;
        bool updateTheme();
        bool syncTabData(const std::vector<TabSnapshot>& tabs, const std::string& active_tab);
        bool syncTabScrollState();
        void syncTabNavigation();
        void scrollTabs(float delta);
        void cycleTab(int direction);
        void selectTab(std::string id);
        bool layoutTabs();

        RmlUIManager* rml_manager_ = nullptr;
        Rml::Context* rml_context_ = nullptr;
        Rml::ElementDocument* document_ = nullptr;

        Rml::Element* resize_handle_el_ = nullptr;
        Rml::Element* splitter_el_ = nullptr;
        Rml::Element* tab_bar_el_ = nullptr;
        RmlTooltipController tooltip_;
        Rml::Element* tab_strip_viewport_el_ = nullptr;

        Rml::DataModelHandle tab_model_;
        std::vector<TabSnapshot> tabs_;
        struct TabTextMetrics {
            Rml::FontFaceHandle font{};
            float dp = 0.0f;
            float width = 0.0f;
        };
        std::vector<TabTextMetrics> tab_text_metrics_;
        bool tab_scroll_pending_ = false;
        bool tab_layout_dirty_ = true;
        bool tab_navigation_dirty_ = true;
        bool tabs_overflow_ = false;
        bool can_scroll_tabs_up_ = false;
        bool can_scroll_tabs_down_ = false;
        Rml::String active_tab_;
        float tab_scroll_top_ = 0.0f;
        bool reveal_active_tab_ = true;
        bool tab_scroll_dragging_ = false;
        float tab_drag_start_y_ = 0.0f;
        float tab_drag_start_scroll_ = 0.0f;

        std::size_t last_theme_signature_ = 0;
        bool has_theme_signature_ = false;
        std::string base_rcss_;
        bool wants_input_ = false;
        bool wants_keyboard_ = false;

        bool splitter_dragging_ = false;
        float splitter_start_mouse_y_ = 0.0f;
        float splitter_start_scene_h_ = 0.0f;

        bool resize_dragging_ = false;
        float resize_start_mouse_x_ = 0.0f;
        float resize_start_width_ = 0.0f;
        bool last_over_resize_handle_ = false;
        Rml::Element* last_blurred_focus_ = nullptr;
        Rml::Element* last_hover_element_ = nullptr;

        CursorRequest cursor_request_{};
        float prev_mouse_x_ = 0;
        float prev_mouse_y_ = 0;

        bool render_needed_ = true;
        float last_dp_ratio_ = 0.0f;
        int last_fbo_w_ = 0;
        int last_fbo_h_ = 0;
        float last_scene_h_ = -1.0f;
        float last_splitter_h_ = -1.0f;
        bool input_dirty_ = false;
        bool last_over_interactive_ = false;
        bool rml_pointer_inside_ = false;
        CachedVulkanContextRender direct_cache_;
    };

} // namespace lfs::vis::gui
