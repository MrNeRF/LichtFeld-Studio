/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"
#include "core/modal_event.hpp"
#include "core/operator_callbacks.hpp"
#include "core/scene.hpp"
#include <cstdint>
#include <string>
#include <string_view>

namespace lfs::vis {

    using ModalEvent = lfs::core::ModalEvent;

    // Use callback types from core
    using CancelOperatorCallback = lfs::core::CancelOperatorCallback;
    using InvokeOperatorCallback = lfs::core::InvokeOperatorCallback;
    using ModalEventCallback = lfs::core::ModalEventCallback;

    class SceneManager;
    class TrainerManager;

    // The bound training model retains the pre-training ROI while training is active.
    [[nodiscard]] LFS_VIS_API bool isTrainingRoi(const core::Scene& scene, const core::SceneNode& node);
    // The dataset's untrained point cloud owns the pre-training ROI (primary) and Crop (secondary).
    [[nodiscard]] LFS_VIS_API bool isPreTrainingPointCloud(const core::Scene& scene, const core::SceneNode& owner);
    // That point cloud's primary volume is the training ROI: it never filters or crops the points.
    [[nodiscard]] LFS_VIS_API bool isPointCloudRoi(const core::Scene& scene, const core::SceneNode& node);
    // builtin.cropbox and its pre-training ROI form builtin.roi edit the primary volume; builtin.crop
    // edits a point cloud's secondary Crop beside it.
    [[nodiscard]] LFS_VIS_API bool isCropToolId(std::string_view id);
    [[nodiscard]] LFS_VIS_API const char* cropToolIdForRole(core::CropRole role);
    // The role the active crop tool edits under owner; secondary only for builtin.crop on a point cloud.
    [[nodiscard]] LFS_VIS_API core::CropRole activeCropRole(const core::SceneNode* owner);
    // Training ignores an ellipsoid ROI, so the dataset point cloud's primary volume cannot become one.
    [[nodiscard]] LFS_VIS_API bool rejectsRoiEllipsoid(const core::Scene& scene, const core::SceneNode* owner, core::CropRole role);

    // Application editing mode
    enum class EditorMode : uint8_t {
        EMPTY,
        VIEWING_SPLATS,
        PRE_TRAINING,
        TRAINING,
        PAUSED,
        FINISHED
    };

    // Tool types for toolbar
    enum class ToolType : uint8_t {
        None,
        Selection,
        Translate,
        Rotate,
        Scale,
        Mirror,
        Align,
        ScaleDistance
    };

    // Selection sub-modes (for selection tool)
    enum class SelectionSubMode : uint8_t {
        Centers = 0,
        Rectangle = 1,
        Polygon = 2,
        Lasso = 3,
        Rings = 4,
        Color = 5,
        Box = 6,
        Sphere = 7
    };

    // Transform coordinate space
    enum class TransformSpace : uint8_t {
        Local,
        World
    };

    // Pivot point for transforms
    enum class PivotMode : uint8_t {
        Origin,      // (0,0,0) in local space
        BoundsCenter // Bounding box center
    };

    // Centralized editor state - single source of truth for tool availability
    class LFS_VIS_API EditorContext : public lfs::core::IOperatorCallbacks {
    public:
        EditorContext() = default;

        // Update state from managers (call once per frame)
        void update(const SceneManager* scene_manager, const TrainerManager* trainer_manager);

        // Mode queries
        [[nodiscard]] bool isTraining() const { return mode_ == EditorMode::TRAINING; }
        [[nodiscard]] bool isToolsDisabled() const {
            return vr_viewing_ || mode_ == EditorMode::TRAINING || mode_ == EditorMode::PAUSED || mode_ == EditorMode::FINISHED;
        }
        void setVrViewing(bool enabled) { vr_viewing_ = enabled; }
        [[nodiscard]] bool isEmpty() const { return mode_ == EditorMode::EMPTY; }

        // Selection queries
        [[nodiscard]] bool hasSelection() const { return has_selection_; }
        [[nodiscard]] core::NodeType getSelectedNodeType() const { return selected_node_type_; }

        // Tool availability
        [[nodiscard]] bool isToolAvailable(ToolType tool) const;

        // Capability queries
        [[nodiscard]] bool canTransformSelectedNode() const;
        [[nodiscard]] bool canSelectGaussians() const;
        // A visible streamed model swaps its splats at any time, so splat-level
        // selection and edits are unsafe while it is shown.
        [[nodiscard]] bool isSplatEditingBlocked() const { return has_visible_streamed_model_; }
        [[nodiscard]] bool forcePointCloudMode() const { return mode_ == EditorMode::PRE_TRAINING; }

        // Active tool management (legacy - will be removed)
        void setActiveTool(ToolType tool);
        [[nodiscard]] ToolType getActiveTool() const { return active_tool_; }
        void armToolRestoreGuard() { tool_restore_guard_ = true; }
        [[nodiscard]] bool consumeToolRestoreGuard() {
            const bool armed = tool_restore_guard_;
            tool_restore_guard_ = false;
            return armed;
        }

        // String-based operator system (Blender-style)
        void setActiveOperator(const std::string& id, const std::string& gizmo_type);
        void clearActiveOperator();
        [[nodiscard]] const std::string& getActiveOperator() const { return active_operator_id_; }
        [[nodiscard]] const std::string& getGizmoType() const { return gizmo_type_; }
        [[nodiscard]] bool hasActiveOperator() const { return !active_operator_id_.empty(); }

        void setGizmoType(const std::string& type);
        void clearGizmo();

        // Python operator callbacks (stored here to avoid static var issues across shared libs)
        // Implements IOperatorCallbacks interface
        void setCancelOperatorCallback(CancelOperatorCallback cb) override { cancel_operator_cb_ = std::move(cb); }
        void setInvokeOperatorCallback(InvokeOperatorCallback cb) override { invoke_operator_cb_ = std::move(cb); }
        void setModalEventCallback(ModalEventCallback cb) override { modal_event_cb_ = std::move(cb); }

        [[nodiscard]] bool hasCancelOperatorCallback() const override { return cancel_operator_cb_ != nullptr; }
        [[nodiscard]] bool hasInvokeOperatorCallback() const override { return invoke_operator_cb_ != nullptr; }
        [[nodiscard]] bool hasModalEventCallback() const override { return modal_event_cb_ != nullptr; }

        void cancelOperator() const override {
            if (cancel_operator_cb_)
                cancel_operator_cb_();
        }
        bool invokeOperator(const char* id) const override { return invoke_operator_cb_ ? invoke_operator_cb_(id) : false; }
        bool dispatchModalEvent(const ModalEvent& evt) const override { return modal_event_cb_ ? modal_event_cb_(evt) : false; }

    private:
        bool vr_viewing_ = false;
        std::uint64_t last_scene_generation_ = 0;
        std::uint64_t last_selection_generation_ = 0;
        bool last_has_scene_manager_ = false;
        bool last_has_trainer_manager_ = false;
        bool last_trainer_running_ = false;
        bool last_trainer_paused_ = false;
        bool last_trainer_finished_ = false;
        std::size_t last_scene_node_count_ = 0;
        bool state_initialized_ = false;
        EditorMode mode_ = EditorMode::EMPTY;
        core::NodeType selected_node_type_ = core::NodeType::SPLAT;
        ToolType active_tool_ = ToolType::None;
        bool has_selection_ = false;
        bool has_gaussians_ = false;
        bool has_editable_transform_selection_ = false;
        bool has_editable_splat_selection_ = false;
        bool has_visible_streamed_model_ = false;
        bool has_editable_align_selection_ = false;
        bool tool_restore_guard_ = false;

        // String-based operator system
        std::string active_operator_id_;
        std::string gizmo_type_;

        // Python operator callbacks
        CancelOperatorCallback cancel_operator_cb_;
        InvokeOperatorCallback invoke_operator_cb_;
        ModalEventCallback modal_event_cb_;
    };

} // namespace lfs::vis
