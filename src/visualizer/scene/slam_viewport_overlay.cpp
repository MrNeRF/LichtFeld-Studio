/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/slam_viewport_overlay.hpp"
#include "core/scene.hpp"
#include "rendering/coordinate_conventions.hpp"

#include <algorithm>
#include <mutex>

namespace lfs::vis {

    namespace {
        std::mutex& overlayMutex() {
            static std::mutex m;
            return m;
        }

        const void*& overlayOwner() {
            static const void* owner = nullptr;
            return owner;
        }

        SlamLiveOverlayData& overlayStorage() {
            static SlamLiveOverlayData data;
            return data;
        }
    } // namespace

    void setSlamLiveOverlayData(const void* owner, SlamLiveOverlayData data) {
        std::lock_guard lock(overlayMutex());
        overlayOwner() = owner;
        overlayStorage() = std::move(data);
    }

    void clearSlamLiveOverlayData(const void* owner) {
        std::lock_guard lock(overlayMutex());
        if (overlayOwner() == owner) {
            overlayOwner() = nullptr;
            overlayStorage() = SlamLiveOverlayData{};
        }
    }

    float slamOverlayWorldScale(const glm::mat4& world) {
        const float sum = glm::length(glm::vec3(world[0])) +
                          glm::length(glm::vec3(world[1])) +
                          glm::length(glm::vec3(world[2]));
        return std::max(1e-4f, sum / 3.0f);
    }

    bool resolveSlamFrustumPose(const core::Scene& scene, SlamLiveOverlayData::LiveFrustum& frustum) {
        const auto* node = scene.getNodeByUuid(frustum.camera_uuid);
        if (!node || !scene.isNodeEffectivelyVisible(node->id))
            return false;
        const auto world = rendering::dataWorldTransformToVisualizerWorld(scene.getWorldTransform(node->id));
        const auto axes = rendering::orthonormalizedRotation(world);
        frustum.center = glm::vec3(world[3]);
        frustum.right = axes[0];
        frustum.down = axes[1];
        frustum.forward = axes[2];
        return true;
    }

    SlamLiveOverlayData getSlamLiveOverlayData(const core::Scene& scene) {
        auto overlay = [] {
            std::lock_guard lock(overlayMutex());
            return overlayStorage();
        }();
        if (!overlay.active)
            return {};
        const auto* root = scene.getNodeByUuid(overlay.root_uuid);
        if (!root || !scene.isNodeEffectivelyVisible(root->id))
            return {};

        const auto world = rendering::dataWorldTransformToVisualizerWorld(scene.getWorldTransform(root->id));
        const float scaled_unit = overlay.map_scale_unit * slamOverlayWorldScale(world);
        overlay.scale_unit = std::max(0.15f, scaled_unit);
        const auto to_world = [&](const glm::vec3& point) { return glm::vec3(world * glm::vec4(point, 1.0f)); };
        for (auto& segment : overlay.trajectory_segments) {
            for (auto& point : segment)
                point = to_world(point);
        }
        for (auto& landmark : overlay.active_landmarks)
            landmark.position = to_world(landmark.position);
        if (overlay.timeline_hover_point)
            overlay.timeline_hover_point = to_world(*overlay.timeline_hover_point);
        for (auto it = overlay.live_frustums.begin(); it != overlay.live_frustums.end();) {
            if (resolveSlamFrustumPose(scene, *it))
                ++it;
            else
                it = overlay.live_frustums.erase(it);
        }

        for (auto it = overlay.sighting_rays.begin(); it != overlay.sighting_rays.end();) {
            const auto lens = std::ranges::find(overlay.live_frustums, it->lens_index,
                                                &SlamLiveOverlayData::LiveFrustum::lens_index);
            if (lens == overlay.live_frustums.end()) {
                it = overlay.sighting_rays.erase(it);
            } else {
                it->origin = lens->center;
                it->target = to_world(it->target);
                ++it;
            }
        }

        for (auto& cue : overlay.loop_cues) {
            cue.earlier_pos = to_world(cue.earlier_pos);
            cue.current_pos = to_world(cue.current_pos);
        }
        return overlay;
    }

} // namespace lfs::vis
