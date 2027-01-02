/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include "gui/utils/native_file_drag.hpp"
#include <RmlUi/Core/Element.h>
#include <RmlUi/Core/EventListener.h>
#include <core/scene.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct SDL_Window;

namespace lfs::vis {
    class SceneManager;
}

namespace lfs::vis::gui {

    struct PanelDrawContext;
    class NativeDragContext;
    struct FileTransferProgressState;

    class SceneGraphElement : public Rml::Element {
    public:
        struct SelectionActionState {
            size_t count = 0;
            bool all_visible = false;
            bool any_visible = false;
            bool has_training_targets = false;
            bool all_training_enabled = false;
            bool any_training_enabled = false;
            bool all_delete_enabled = false;
        };

        LFS_VIS_API explicit SceneGraphElement(const Rml::String& tag);
        ~SceneGraphElement() override;

        void setPanelScreenOffset(float x, float y);
        void setFilterText(std::string_view text);
        void setSelectionMarkersVisible(bool visible);
        [[nodiscard]] bool selectionMarkersVisible() const { return selection_markers_visible_; }
        [[nodiscard]] LFS_VIS_API bool syncFromScene(const PanelDrawContext& ctx);
        [[nodiscard]] bool executeContextMenuAction(std::string_view action);
        [[nodiscard]] bool needsAnimationFrame() const {
            return external_armed_ || (drag_source_id_ != core::NULL_NODE && auto_expand_deadline_ != std::chrono::steady_clock::time_point{}) ||
                   !just_moved_ids_.empty();
        }

        [[nodiscard]] size_t rootCount() const { return root_count_; }
        [[nodiscard]] size_t modelCount() const { return model_count_; }
        [[nodiscard]] size_t nodeCount() const { return node_snapshots_.size(); }
        [[nodiscard]] size_t selectedCount() const { return selected_ids_.size(); }
        [[nodiscard]] std::unordered_set<int> visibleCameraUids() const;
        [[nodiscard]] SelectionActionState selectionActionState() const;
        void setSelectedVisibility(bool visible);
        void setSelectedTrainingEnabled(bool enabled);
        void requestDeleteSelection();
        [[nodiscard]] bool selectAllIfFocused();
        [[nodiscard]] bool toggleSelectedVisibilityIfFocused();
        [[nodiscard]] bool toggleSelectedTrainingIfFocused();
        void clearSelectedNodes();
        [[nodiscard]] const std::string& filterText() const { return filter_text_; }
        [[nodiscard]] bool hasNodes() const { return scene_has_nodes_; }
        [[nodiscard]] bool modelsCollapsed() const { return false; }
        void cancelDrag();
        void setModelsCollapsed(bool collapsed);
        [[nodiscard]] const std::unordered_set<core::NodeId>& collapsedIds() const {
            return collapsed_ids_;
        }
        void applySessionCollapseUuids(const std::vector<std::string>& uuids);
        void clearSessionCollapseUuids();
        [[nodiscard]] bool hasSessionCollapseUuids() const {
            return session_collapse_pending_;
        }

        [[nodiscard]] static bool ownsContextMenuAction(std::string_view action);

    protected:
        void OnUpdate() override;
        void OnResize() override;
        bool GetIntrinsicDimensions(Rml::Vector2f& dimensions, float& ratio) override;
        void ProcessDefaultAction(Rml::Event& event) override;

    private:
        struct RenameInputListener : Rml::EventListener {
            SceneGraphElement* owner = nullptr;
            void ProcessEvent(Rml::Event& event) override;
        };

        struct DragListener : Rml::EventListener {
            SceneGraphElement* owner = nullptr;
            void ProcessEvent(Rml::Event& event) override;
        };

        static constexpr size_t kUnsetVisibleRange = std::numeric_limits<size_t>::max();

        struct NodeSnapshot {
            core::NodeId id = core::NULL_NODE;
            core::NodeId parent_id = core::NULL_NODE;
            std::vector<core::NodeId> children;
            core::NodeType type = core::NodeType::GROUP;
            bool temporal_dataset = false;
            bool temporal_splat = false;
            std::string name;
            bool temporal_observation = false;
            bool temporal_camera_group = false;
            bool visible = true;
            bool camera_frustum_container = false;
            bool has_children = false;
            bool training_enabled = true;
            bool training_mixed = false;
            size_t training_enabled_count = 0;
            size_t training_total_count = 0;
            bool can_toggle_training = false;
            std::string label;
            bool locked = false;
            bool draggable = false;
            bool has_mask = false;
            bool can_delete = false;
            bool delete_enabled = false;
            bool can_rename = false;
            bool rename_enabled = false;
            int camera_uid = -1;
            std::vector<std::string> camera_view_labels;
            std::optional<std::string> camera_loss_icon_color;
            bool roi_volume = false;
        };

        struct VirtualCameraView {
            core::NodeId id = core::NULL_NODE;
            core::NodeId parent_id = core::NULL_NODE;
            int camera_uid = -1;
            int view_index = -1;
            std::string label;
        };

        struct FlatRow {
            core::NodeId id = core::NULL_NODE;
            core::NodeType type = core::NodeType::GROUP;
            bool temporal_dataset = false;
            bool temporal_splat = false;
            int depth = 0;
            size_t parent_row = kUnsetVisibleRange;
            bool has_next_sibling = false;
            bool visible = true;
            bool has_children = false;
            bool collapsed = false;
            bool draggable = false;
            bool training_enabled = true;
            bool training_mixed = false;
            size_t training_enabled_count = 0;
            size_t training_total_count = 0;
            bool can_toggle_training = false;
            std::string name;
            std::string label;
            std::string node_id_text;
            std::string encoded_label;
            std::string padding_left_dp;
            bool has_mask = false;
            bool can_delete = false;
            bool delete_enabled = false;
            bool can_rename = false;
            bool rename_enabled = false;
            std::optional<std::string> camera_loss_icon_color;
            bool roi_volume = false;
            bool is_virtual_camera_view = false;
            core::NodeId parent_camera_id = core::NULL_NODE;
            int camera_uid = -1;
            int camera_view_index = -1;
        };

        struct RowSlot {
            Rml::Element* root = nullptr;
            Rml::Element* content = nullptr;
            std::vector<Rml::Element*> guides;
            Rml::Element* selection_checkbox = nullptr;
            Rml::Element* vis_icon = nullptr;
            Rml::Element* transport_icon = nullptr;
            Rml::Element* delete_icon = nullptr;
            Rml::Element* training_toggle_icon = nullptr;
            Rml::Element* training_mixed_mark = nullptr;
            Rml::Element* type_icon = nullptr;
            Rml::Element* mask_icon = nullptr;
            Rml::Element* expand_toggle = nullptr;
            Rml::Element* leaf_spacer = nullptr;
            Rml::Element* rename_input = nullptr;
            Rml::Element* node_name = nullptr;
            core::NodeId bound_id = core::NULL_NODE;
            bool visible = false;
        };

        NativeDragContext* external_context_ = nullptr;
        FileProvider external_provider_;
        std::shared_ptr<FileTransferProgressState> external_progress_;
        std::future<FileDragResult> external_result_;
        SDL_Window* external_window_ = nullptr;
        void beginExternalTransfer(core::NodeId id, bool outside_only = false, std::vector<core::NodeId> ids = {});
        void updateExternalTransfer();
        glm::vec2 external_origin_{0.0f};
        bool external_outside_only_ = false;
        glm::vec4 external_window_bounds_{};
        bool external_armed_ = false;
        bool external_native_active_ = false;
        void ensureDom();
        void ensureRowPool(size_t count);
        void clear();
        void markStateDirty();
        void claimRenameTextInputFocus() const;
        void captureRenameBuffer();
        void rebuildFlatRows(const core::Scene& scene);
        bool syncSelectionFromScene(const core::Scene& scene, lfs::vis::SceneManager* scene_manager);
        void captureSceneSnapshot(const core::Scene& scene,
                                  std::unordered_map<core::NodeId, NodeSnapshot>& snapshots,
                                  std::vector<core::NodeId>& root_ids);
        bool syncTrainingTopologyLabel(const core::Scene& scene, bool update_cached_rows);
        bool syncCameraLossIconColors(const core::Scene& scene, bool update_cached_rows);
        bool syncCameraFrustumVisibility();
        void appendSnapshotRows(core::NodeId node_id, int depth, std::vector<FlatRow>& rows,
                                std::unordered_map<core::NodeId, VirtualCameraView>& virtual_views,
                                const std::string& filter_text_lower) const;
        [[nodiscard]] const VirtualCameraView* findVirtualCameraView(core::NodeId id) const;
        void rebuildIndex();
        void syncVisibleRows(bool force);
        void bindGuides(RowSlot& slot, const FlatRow& row);
        void bindRow(RowSlot& slot, const FlatRow& row, size_t absolute_index);
        void hideRow(RowSlot& slot);
        void updateHeader();
        void updateContentHeight();
        void scrollNodeIntoView(core::NodeId node_id);
        void scrollNodeIntoViewCentered(core::NodeId node_id);
        void focusTree();
        void beginRename(core::NodeId node_id);
        void confirmRename();
        void cancelRename();
        void handleInlineAction(const std::string& action, core::NodeId node_id);
        [[nodiscard]] std::pair<bool, bool> checkboxState(core::NodeId node_id) const;
        void collectCheckboxSelectionIds(core::NodeId node_id,
                                         std::vector<core::NodeId>& ids) const;
        void toggleCheckboxSelection(core::NodeId node_id);
        void selectHierarchyFromSelection();
        void selectHierarchy(core::NodeId node_id);
        void collectHierarchyIds(core::NodeId node_id,
                                 std::unordered_set<core::NodeId>& ids) const;
        void handlePrimaryClick(core::NodeId node_id);
        [[nodiscard]] bool selectionContainsOnlyCamerasInGroup(core::NodeId node_id) const;
        void handleSecondaryClick(core::NodeId node_id, float mouse_x, float mouse_y);
        bool activateNode(core::NodeId node_id);
        bool selectKeyboardRow(size_t row_index, bool extend, bool toggle);
        bool moveSelectionCursor(int delta, bool extend, bool toggle);
        std::vector<core::NodeId> rangeSelectionIds(core::NodeId a, core::NodeId b) const;
        core::NodeId selectionCursor() const;
        bool isTextInputTarget(Rml::Element* target) const;
        RowSlot* rowSlotFromTarget(Rml::Element* target);
        const RowSlot* rowSlotFromTarget(Rml::Element* target) const;
        core::NodeId nodeIdFromTarget(Rml::Element* target) const;
        void toggleExpand(core::NodeId node_id);
        void toggleModelsSection();
        void updateDropTarget(RowSlot* hovered_slot, core::NodeId hovered_id, float mouse_y,
                              bool allow_empty_root_end);
        void clearDropState();
        void commitDrop();
        void showDragGhost(core::NodeId node_id, float mouse_x, float mouse_y);
        void moveDragGhost(float mouse_x, float mouse_y);
        void hideDragGhost();
        void handleDragEvent(Rml::Event& event);
        void updateDragAutoScroll(float mouse_y);
        void updateDragAutoExpand(core::NodeId hovered_id);
        [[nodiscard]] std::vector<core::NodeId> draggedNodeIds() const;
        [[nodiscard]] std::vector<core::NodeId> selectedDraggableNodeIds() const;
        [[nodiscard]] bool isValidDropContainer(core::NodeId container_id) const;
        [[nodiscard]] int siblingIndexOf(core::NodeId node_id) const;
        void showContextMenu(core::NodeId node_id, float mouse_x, float mouse_y);
        void showModelsHeaderContextMenu(float mouse_x, float mouse_y);
        bool isModelsHeaderTarget(Rml::Element* target) const;
        void requestDeleteNodes(const std::vector<core::NodeId>& node_ids);
        void deleteSelectedNodes();
        void toggleChildrenTraining(core::NodeId group_id, bool enabled);
        void toggleSelectedTraining(bool enabled);
        void executeAction(const std::string& action);
        void groupSelectedNodes();
        void ungroupSelectedNode();

        Rml::Element* content_el_ = nullptr;
        Rml::Element* header_el_ = nullptr;
        Rml::Element* header_arrow_el_ = nullptr;
        Rml::Element* header_label_el_ = nullptr;

        std::vector<RowSlot> row_slots_;
        std::unordered_map<core::NodeId, NodeSnapshot> node_snapshots_;
        std::unordered_map<core::NodeId, VirtualCameraView> virtual_camera_views_;
        std::vector<core::NodeId> root_ids_;
        std::vector<FlatRow> flat_rows_;
        std::unordered_map<core::NodeId, size_t> flat_index_by_id_;
        std::unordered_set<core::NodeId> collapsed_ids_;
        std::unordered_set<core::NodeId> selected_ids_;
        bool selection_markers_visible_ = false;
        core::NodeId pending_reveal_node_id_ = core::NULL_NODE;

        std::string filter_text_;
        std::string last_training_model_node_name_;
        core::NodeId click_anchor_id_ = core::NULL_NODE;
        core::NodeId keyboard_cursor_id_ = core::NULL_NODE;
        bool camera_preview_navigation_active_ = false;
        core::NodeId rename_node_id_ = core::NULL_NODE;
        std::string rename_buffer_;
        bool rename_conflict_modal_pending_ = false;
        RenameInputListener rename_input_listener_;
        DragListener drag_listener_;
        core::NodeId context_menu_node_id_ = core::NULL_NODE;
        core::NodeId drag_source_id_ = core::NULL_NODE;
        std::vector<core::NodeId> drag_node_ids_;
        uint64_t drag_payload_token_ = 0;
        core::NodeId drop_into_group_id_ = core::NULL_NODE;
        core::NodeId drop_parent_id_ = core::NULL_NODE;
        int drop_index_ = -1;
        bool drop_valid_ = false;
        Rml::Element* insertion_line_ = nullptr;
        Rml::Element* insertion_line_dot_ = nullptr;
        Rml::Element* drag_ghost_ = nullptr;
        Rml::Element* drag_ghost_icon_ = nullptr;
        Rml::Element* drag_ghost_name_ = nullptr;
        Rml::Element* drag_ghost_badge_ = nullptr;
        core::NodeId auto_expanded_group_id_ = core::NULL_NODE;
        core::NodeId auto_expand_hovered_group_id_ = core::NULL_NODE;
        core::NodeId dropped_into_auto_expanded_group_id_ = core::NULL_NODE;
        std::chrono::steady_clock::time_point auto_expand_deadline_{};
        std::chrono::steady_clock::time_point last_drag_scroll_time_{};
        bool ghost_fade_pending_ = false;
        bool drag_cancelled_ = false;
        core::NodeId drag_hovered_id_ = core::NULL_NODE;
        std::unordered_set<core::NodeId> just_moved_ids_;
        std::chrono::steady_clock::time_point just_moved_deadline_{};
        bool models_collapsed_ = false;
        bool session_collapse_pending_ = false;
        std::unordered_set<std::string> session_collapsed_uuids_;
        bool scene_has_nodes_ = false;
        size_t root_count_ = 0;
        size_t model_count_ = 0;
        bool invert_masks_ = false;
        bool last_undistort_active_ = false;
        bool dom_dirty_ = true;
        bool tree_rebuild_needed_ = true;
        bool rename_focus_pending_ = false;
        bool last_delete_training_node_allowed_ = true;
        uint64_t last_scene_generation_ = 0;
        uint64_t state_revision_ = 1;
        uint64_t last_bound_revision_ = 0;
        uint64_t transport_revision_ = 0;
        bool sequence_playing_ = false;
        bool transport_export_locked_ = false;
        uint32_t last_selection_generation_ = std::numeric_limits<uint32_t>::max();
        size_t last_training_model_gaussian_count_ = std::numeric_limits<size_t>::max();
        const void* last_loss_color_trainer_ = nullptr;
        uint64_t last_loss_color_generation_ = std::numeric_limits<uint64_t>::max();
        uint64_t last_loss_color_scene_gen_ = std::numeric_limits<uint64_t>::max();
        std::optional<bool> last_camera_frustum_visible_;
        size_t last_visible_start_ = kUnsetVisibleRange;
        size_t last_visible_end_ = kUnsetVisibleRange;
        float last_bound_dp_ratio_ = -1.0f;
        float last_client_height_ = -1.0f;
        float last_content_height_ = -1.0f;
        std::vector<std::string> row_top_dp_cache_;
        float panel_screen_x_ = 0.0f;
        float panel_screen_y_ = 0.0f;

        static constexpr int kRowHeightDpInt = 20;
        static constexpr float kRowHeightDp = 20.0f;
        static constexpr int kOverscanRows = 12;
        static constexpr int kAutoCollapseCameraGroupThreshold = 25;
    };

} // namespace lfs::vis::gui
