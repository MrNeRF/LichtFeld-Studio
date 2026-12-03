/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/point_cloud.hpp"
#include "core/scene.hpp"

namespace lfs::vis::gui {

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
        const auto* node = scene.getNodeById(id);
        if (!node || node->type != core::NodeType::GROUP) {
            return false;
        }
        size_t splat_count = 0;
        bool has_temporal = false;
        const auto inspect = [&](const auto& self, const core::SceneNode& current) -> void {
            if (current.type == core::NodeType::SPLAT && current.model) {
                ++splat_count;
                if (current.model->has_temporal_motion() || current.model->temporal_time_range.has_value()) {
                    has_temporal = true;
                }
            }
            for (const auto child_id : current.children) {
                if (const auto* child = scene.getNodeById(child_id)) {
                    self(self, *child);
                }
            }
        };
        inspect(inspect, *node);
        return splat_count > 0 && !(has_temporal && splat_count > 1);
    }

} // namespace lfs::vis::gui
