/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/editor_context.hpp"
#include "scene/scene_manager.hpp"
#include "tools/unified_tool_registry.hpp"
#include "training/training_manager.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/core/services.hpp"
#include "visualizer/gui_capabilities.hpp"

#include <string_view>

namespace lfs::vis {

    bool isTrainingRoi(const core::Scene& scene, const core::SceneNode& node) {
        const auto* owner = scene.getNodeById(node.parent_id);
        return owner && !scene.getTrainingModelNodeUuid().is_nil() &&
               owner->uuid == scene.getTrainingModelNodeUuid() &&
               node.cropRole() == core::CropRole::Primary;
    }

    bool isPreTrainingPointCloud(const core::Scene& scene, const core::SceneNode& owner) {
        return owner.type == core::NodeType::POINTCLOUD && scene.getDatasetPointCloudNode() == &owner;
    }

    bool isPointCloudRoi(const core::Scene& scene, const core::SceneNode& node) {
        const auto* owner = scene.getNodeById(node.parent_id);
        return owner && node.cropRole() == core::CropRole::Primary && isPreTrainingPointCloud(scene, *owner);
    }

    bool isCropToolId(const std::string_view id) {
        return id == "builtin.cropbox" || id == "builtin.roi" || id == "builtin.crop";
    }

    const char* cropToolIdForRole(const core::CropRole role) {
        // The registry resolves builtin.cropbox to builtin.roi while the point cloud is forced.
        return role == core::CropRole::Secondary ? "builtin.crop" : "builtin.cropbox";
    }

    core::CropRole activeCropRole(const core::SceneNode* owner) {
        return owner && owner->type == core::NodeType::POINTCLOUD &&
                       UnifiedToolRegistry::instance().getActiveTool() == "builtin.crop"
                   ? core::CropRole::Secondary
                   : core::CropRole::Primary;
    }

    bool rejectsRoiEllipsoid(const core::Scene& scene, const core::SceneNode* owner, const core::CropRole role) {
        return owner && role == core::CropRole::Primary && isPreTrainingPointCloud(scene, *owner);
    }

    namespace {
        [[nodiscard]] std::string formatTransformSelectionError(const bool has_editable,
                                                                const bool found_locked,
                                                                const bool found_untransformable) {
            if (found_locked && found_untransformable)
                return "selection contains locked or unsupported nodes";
            if (found_locked)
                return has_editable ? "selection contains locked nodes" : "selection is locked";
            if (found_untransformable)
                return has_editable ? "selection contains unsupported nodes" : "select parent node";
            return "No transform targets provided";
        }

        // Switching tools leaves the crop tool and selects the volume's parent,
        // so a selected crop volume makes its parent the tool target.
        [[nodiscard]] const core::SceneNode* toolTargetNode(const core::Scene& scene, const core::SceneNode& node) {
            if (node.type == core::NodeType::CROPBOX || node.type == core::NodeType::ELLIPSOID ||
                node.type == core::NodeType::CROP_POLYGON)
                return scene.getNodeById(node.parent_id);
            return &node;
        }

        [[nodiscard]] std::string_view activeToolId(const ToolType tool) noexcept {
            switch (tool) {
            case ToolType::Selection: return "builtin.select";
            case ToolType::Translate: return "builtin.translate";
            case ToolType::Rotate: return "builtin.rotate";
            case ToolType::Scale: return "builtin.scale";
            case ToolType::Mirror: return "builtin.mirror";
            case ToolType::Align: return "builtin.align";
            case ToolType::ScaleDistance: return "builtin.scale_distance";
            case ToolType::None:
            default: return {};
            }
        }
    } // namespace

    void EditorContext::update(const SceneManager* scene_manager, const TrainerManager* trainer_manager) {
        const auto scene_generation = app_store().scene_generation.get();
        const auto selection_generation = app_store().selection_generation.get();
        const bool has_scene_manager = scene_manager != nullptr;
        const bool has_trainer_manager = trainer_manager != nullptr;
        const bool trainer_running = trainer_manager && trainer_manager->isTrainingActive();
        const bool trainer_paused = trainer_manager && trainer_manager->isPaused();
        const bool trainer_finished = trainer_manager && trainer_manager->isFinished();
        const std::size_t scene_node_count = scene_manager ? scene_manager->getScene().getNodeCount() : 0;
        if (state_initialized_ &&
            scene_generation == last_scene_generation_ &&
            selection_generation == last_selection_generation_ &&
            has_scene_manager == last_has_scene_manager_ &&
            has_trainer_manager == last_has_trainer_manager_ &&
            trainer_running == last_trainer_running_ &&
            trainer_paused == last_trainer_paused_ &&
            trainer_finished == last_trainer_finished_ &&
            scene_node_count == last_scene_node_count_)
            return;

        last_scene_generation_ = scene_generation;
        last_selection_generation_ = selection_generation;
        last_has_scene_manager_ = has_scene_manager;
        last_has_trainer_manager_ = has_trainer_manager;
        last_trainer_running_ = trainer_running;
        last_trainer_paused_ = trainer_paused;
        last_trainer_finished_ = trainer_finished;
        last_scene_node_count_ = scene_node_count;
        state_initialized_ = true;

        if (!scene_manager) {
            mode_ = EditorMode::EMPTY;
            has_selection_ = false;
            has_gaussians_ = false;
            has_editable_transform_selection_ = false;
            has_splat_selection_ = false;
            has_editable_splat_selection_ = false;
            has_editable_align_selection_ = false;
            has_locked_align_selection_ = false;
            transform_selection_error_.clear();
            selected_node_type_ = core::NodeType::SPLAT;
            return;
        }

        // Determine mode based on training state
        if (trainer_manager) {
            if (trainer_manager->isTrainingActive()) {
                mode_ = EditorMode::TRAINING;
            } else if (trainer_manager->isPaused()) {
                mode_ = EditorMode::PAUSED;
            } else if (trainer_manager->isFinished()) {
                mode_ = EditorMode::FINISHED;
            } else if (scene_manager->hasDataset()) {
                const auto* model = scene_manager->getScene().getTrainingModel();
                mode_ = model ? EditorMode::VIEWING_SPLATS : EditorMode::PRE_TRAINING;
            } else if (scene_manager->getScene().getNodeCount() > 0) {
                mode_ = EditorMode::VIEWING_SPLATS;
            } else {
                mode_ = EditorMode::EMPTY;
            }
        } else {
            if (scene_manager->hasDataset()) {
                const auto* model = scene_manager->getScene().getTrainingModel();
                mode_ = model ? EditorMode::VIEWING_SPLATS : EditorMode::PRE_TRAINING;
            } else if (scene_manager->getScene().getNodeCount() > 0) {
                mode_ = EditorMode::VIEWING_SPLATS;
            } else {
                mode_ = EditorMode::EMPTY;
            }
        }

        // Update selection state
        const auto selected_node_ids = scene_manager->getSelectedNodeIds();
        has_selection_ = !selected_node_ids.empty();
        has_editable_transform_selection_ = false;
        has_splat_selection_ = false;
        has_editable_splat_selection_ = false;
        has_editable_align_selection_ = false;
        has_locked_align_selection_ = false;
        transform_selection_error_.clear();
        selected_node_type_ = core::NodeType::SPLAT;

        if (has_selection_) {
            const auto& scene = scene_manager->getScene();
            bool found_locked = false;
            bool found_untransformable = false;
            bool has_editable_transform_target = false;
            bool selected_type_initialized = false;

            for (const auto id : selected_node_ids) {
                const auto* const node = scene.getNodeById(id);
                if (!node)
                    continue;

                if (!selected_type_initialized) {
                    selected_node_type_ = node->type;
                    selected_type_initialized = true;
                }

                const auto* const target = toolTargetNode(scene, *node);
                if (!target)
                    continue;

                const bool locked = scene.isNodeEffectivelyLocked(target->id);
                const bool transformable = cap::isTransformableNodeType(target->type);
                if (!transformable) {
                    found_untransformable = true;
                } else if (locked) {
                    found_locked = true;
                } else {
                    has_editable_transform_target = true;
                }

                const auto inspect_splats = [&](const core::SceneNode& current, const bool ancestor_locked,
                                                const auto& self) -> void {
                    const bool current_locked = ancestor_locked || static_cast<bool>(current.locked);
                    if (current.type == core::NodeType::SPLAT) {
                        has_splat_selection_ = true;
                        if (!current_locked && current.model)
                            has_editable_splat_selection_ = true;
                    } else {
                        for (const auto child_id : current.children)
                            if (const auto* child = scene.getNodeById(child_id))
                                self(*child, current_locked, self);
                    }
                };
                inspect_splats(*target, false, inspect_splats);

                if (cap::isAlignTransformTargetType(target->type)) {
                    if (locked) {
                        has_locked_align_selection_ = true;
                    } else {
                        has_editable_align_selection_ = true;
                    }
                }
            }

            has_editable_transform_selection_ =
                has_editable_transform_target && !found_locked && !found_untransformable;
            if (!has_editable_transform_selection_) {
                transform_selection_error_ =
                    formatTransformSelectionError(has_editable_transform_target,
                                                  found_locked,
                                                  found_untransformable);
            }
        }

        has_gaussians_ = (mode_ == EditorMode::VIEWING_SPLATS ||
                          mode_ == EditorMode::TRAINING ||
                          mode_ == EditorMode::PAUSED ||
                          mode_ == EditorMode::FINISHED);
    }

    bool EditorContext::canTransformSelectedNode() const {
        return has_selection_ && !isToolsDisabled() && has_editable_transform_selection_;
    }

    bool EditorContext::canSelectGaussians() const {
        return has_gaussians_ && !isToolsDisabled();
    }

    bool EditorContext::isToolAvailable(const ToolType tool) const {
        // Leaving a tool is always possible, also while training disables the tools.
        if (tool == ToolType::None)
            return true;
        if (isToolsDisabled() || !has_selection_)
            return false;

        switch (tool) {
        case ToolType::None:
            return true;
        case ToolType::Selection:
            return has_gaussians_;
        case ToolType::Mirror:
            return has_gaussians_ && has_editable_splat_selection_;
        case ToolType::Translate:
        case ToolType::Rotate:
        case ToolType::Scale:
            return canTransformSelectedNode();
        case ToolType::Align:
        case ToolType::ScaleDistance:
            return has_editable_align_selection_;
        }
        return false;
    }

    const char* EditorContext::getToolUnavailableReason(const ToolType tool) const {
        if (isToolsDisabled())
            return "switch to edit mode first";
        if (!has_selection_ && tool != ToolType::None)
            return "no node selected";

        switch (tool) {
        case ToolType::None:
            return nullptr;
        case ToolType::Selection:
            return has_gaussians_ ? nullptr : "no gaussians";
        case ToolType::Mirror:
            if (!has_gaussians_)
                return "no gaussians";
            if (has_editable_splat_selection_)
                return nullptr;
            if (has_splat_selection_)
                return "selection is locked";
            return "select PLY node";
        case ToolType::Translate:
        case ToolType::Rotate:
        case ToolType::Scale:
            if (canTransformSelectedNode())
                return nullptr;
            return transform_selection_error_.empty() ? "select parent node" : transform_selection_error_.c_str();
        case ToolType::Align:
        case ToolType::ScaleDistance:
            if (has_editable_align_selection_)
                return nullptr;
            if (has_locked_align_selection_)
                return "selection is locked";
            return "select transformable node";
        }
        return nullptr;
    }

    void EditorContext::setActiveTool(const ToolType tool) {
        if (isToolAvailable(tool)) {
            active_tool_ = tool;
            clearActiveOperator();
        }
    }

    void EditorContext::setActiveOperator(const std::string& id, const std::string& gizmo_type) {
        LOG_DEBUG("EditorContext::setActiveOperator: id='{}', gizmo_type='{}'", id, gizmo_type);
        active_operator_id_ = id == "builtin.cropbox" && forcePointCloudMode() ? "builtin.roi" : id;
        gizmo_type_ = gizmo_type;
        app_store().active_tool.set(active_operator_id_);
        LOG_DEBUG("EditorContext::setActiveOperator: active_operator_id_='{}', hasActive={}",
                  active_operator_id_, !active_operator_id_.empty());
    }

    void EditorContext::clearActiveOperator() {
        LOG_DEBUG("EditorContext::clearActiveOperator: was '{}'", active_operator_id_);
        active_operator_id_.clear();
        gizmo_type_.clear();
        app_store().active_tool.set(std::string(activeToolId(active_tool_)));
    }

    void EditorContext::setGizmoType(const std::string& type) { gizmo_type_ = type; }

    void EditorContext::clearGizmo() { gizmo_type_.clear(); }

} // namespace lfs::vis
