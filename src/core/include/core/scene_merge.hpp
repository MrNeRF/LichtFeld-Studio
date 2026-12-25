/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/scene.hpp"
#include "core/splat_data_transform.hpp"

#include <expected>
#include <limits>

namespace lfs::core {

    using GroupMergeInputs = std::vector<std::pair<const SplatData*, glm::mat4>>;

    [[nodiscard]] inline std::expected<void, const char*> validateGroupMergePlayback(const GroupMergeInputs& inputs) {
        const TemporalSplatTimeRange* range = nullptr;
        const TemporalPlaybackTimeline* timeline = nullptr;
        bool has_unclipped_motion = false;
        size_t clip_count = 0;
        for (const auto& [model, pose] : inputs) {
            if (!model)
                return std::unexpected("missing splat model");
            if (!model->temporal_time_range && !model->temporal_rows && !model->playback_timeline)
                continue;
            if (!model->has_temporal_motion() || !model->temporal_time_range->valid())
                return std::unexpected("incomplete temporal motion or invalid time range");
            if (!supports_temporal_splat_transform(pose))
                return std::unexpected("unsupported temporal transform");
            if (model->lod_tree)
                return std::unexpected("temporal LOD model");
            const auto& time = *model->temporal_time_range;
            if (range && (range->first_seconds != time.first_seconds || range->last_seconds != time.last_seconds))
                return std::unexpected("different time ranges");
            range = &time;
            if (const auto& clip = model->playback_timeline) {
                if (!clip->valid(model->size(), time.first_seconds, time.last_seconds) ||
                    clip->clips.size() > static_cast<size_t>(std::numeric_limits<int>::max()) - clip_count ||
                    (timeline && (timeline->fps != clip->fps || timeline->frames != clip->frames ||
                                  timeline->opacity_cutoff != clip->opacity_cutoff)))
                    return std::unexpected("invalid or incompatible clip timing or opacity cutoff");
                clip_count += clip->clips.size();
                timeline = clip.get();
            } else {
                has_unclipped_motion = true;
            }
        }
        if (has_unclipped_motion && timeline && timeline->opacity_cutoff != 0.0)
            return std::unexpected("unclipped motion would inherit an opacity cutoff");
        return {};
    }

    [[nodiscard]] inline std::expected<GroupMergeInputs, const char*> collectGroupMergeInputs(const Scene& scene, const NodeId group) {
        const auto* root = scene.getNodeById(group);
        if (!root || root->type != NodeType::GROUP)
            return std::unexpected("expected a group");

        for (auto parent = scene.getNodeById(root->parent_id); parent; parent = scene.getNodeById(parent->parent_id)) {
            if (parent->type == NodeType::PLY_SEQUENCE)
                return std::unexpected("group belongs to a numbered sequence");
        }

        GroupMergeInputs inputs;
        const char* rejection = nullptr;
        const auto visit = [&](const auto& self, const SceneNode& node, const glm::mat4& parent) -> bool {
            // Resident frames are only a subset of a numbered source.
            if (node.type == NodeType::PLY_SEQUENCE || node.locked) {
                rejection = node.locked ? "locked node" : "group contains a numbered sequence";
                return false;
            }
            const auto pose = parent * node.local_transform.get();
            if (node.type == NodeType::SPLAT && node.model)
                inputs.emplace_back(node.model.get(), pose);
            for (const auto id : node.children) {
                if (const auto* child = scene.getNodeById(id); child && !self(self, *child, pose))
                    return false;
            }
            return true;
        };
        if (!visit(visit, *root, glm::mat4(1.0f)))
            return std::unexpected(rejection);
        if (inputs.empty())
            return std::unexpected("group contains no splats");
        if (const auto valid = validateGroupMergePlayback(inputs); !valid)
            return std::unexpected(valid.error());
        return inputs;
    }

    struct GroupMergeRemovalPlan {
        std::vector<NodeId> removed;
        size_t kept = 0;
    };

    [[nodiscard]] inline GroupMergeRemovalPlan planGroupMergeRemoval(const Scene& scene, const NodeId group) {
        GroupMergeRemovalPlan plan;
        const auto visit = [&](const auto& self, const NodeId id) -> void {
            const auto* node = scene.getNodeById(id);
            if (!node)
                return;
            const auto* parent = scene.getNodeById(node->parent_id);
            const bool splat_helper = (node->type == NodeType::CROPBOX || node->type == NodeType::ELLIPSOID ||
                                       node->type == NodeType::CROP_POLYGON) &&
                                      parent && parent->type == NodeType::SPLAT && parent->model;
            if (node->type == NodeType::GROUP || (node->type == NodeType::SPLAT && node->model) || splat_helper)
                plan.removed.push_back(id);
            else
                ++plan.kept;
            for (const auto child : node->children)
                self(self, child);
        };
        visit(visit, group);
        return plan;
    }

    inline void removeGroupForMerge(Scene& scene, const GroupMergeRemovalPlan& plan) {
        if (plan.removed.empty())
            return;
        if (plan.kept == 0) {
            scene.removeNodeById(plan.removed.front(), false);
            return;
        }
        // Remove consumed nodes from the leaves up. Remaining children retain their
        // attachments and inherit the removed parent's pose without a matrix inverse.
        for (auto it = plan.removed.rbegin(); it != plan.removed.rend(); ++it) {
            const auto* node = scene.getNodeById(*it);
            if (!node)
                continue;
            for (const auto child_id : node->children) {
                scene.setNodeTransform(child_id, node->local_transform.get() * scene.getNodeTransform(child_id));
                if (!node->visible)
                    scene.setNodeVisibility(child_id, false);
            }
            scene.removeNodeById(*it, true);
        }
    }

} // namespace lfs::core
