/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/point_cloud.hpp"
#include "core/scene_merge.hpp"

#include <optional>

namespace lfs::vis {
    class SceneManager;
}

namespace lfs::vis::gui {

    // Shortcut actions also run when the scene panel is hidden or has not refreshed yet.
    [[nodiscard]] bool isTrainingTarget(const core::Scene& scene, const core::SceneNode& node);
    bool selectAllSceneNodes(SceneManager& manager);
    bool setSceneSelectionVisibility(SceneManager& manager, std::optional<bool> visible = std::nullopt);
    bool setSceneSelectionTraining(SceneManager& manager, std::optional<bool> enabled = std::nullopt);

    [[nodiscard]] inline bool isNodeComparableForSplitView(const core::Scene& scene, const core::NodeId id) {
        const auto* node = scene.getNodeById(id);
        if (!node) {
            return false;
        }
        switch (node->type) {
        case core::NodeType::SPLAT:
            if (node->model && node->model->size() > 0) {
                return true;
            }
            for (const auto& slot : scene.getCombinedSplatNodeSlots()) {
                if (slot.node && slot.node->id == node->id &&
                    slot.node->gaussian_count.load(std::memory_order_acquire) > 0) {
                    return true;
                }
            }
            return false;
        case core::NodeType::POINTCLOUD:
            return node->point_cloud && node->point_cloud->size() > 0;
        case core::NodeType::MESH:
            return node->mesh != nullptr && scene.isNodeEffectivelyVisible(node->id);
        default:
            return false;
        }
    }

    [[nodiscard]] inline bool showGroupMergeAction(const core::Scene& scene, const core::NodeId id) {
        return core::collectGroupMergeInputs(scene, id).has_value();
    }

} // namespace lfs::vis::gui
