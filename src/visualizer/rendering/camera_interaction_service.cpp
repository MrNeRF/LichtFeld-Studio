/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "camera_interaction_service.hpp"
#include "camera_frustum_style.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering.hpp"
#include "scene/scene_manager.hpp"
#include <algorithm>
#include <map>
#include <unordered_map>

namespace lfs::vis {
    namespace {
        struct StyledCamera {
            std::weak_ptr<const core::Camera> camera;
            CameraFrustumStyle style;
        };
        std::unordered_map<const core::Camera*, StyledCamera>& cameraStyles() {
            static std::unordered_map<const core::Camera*, StyledCamera> styles;
            return styles;
        }
    } // namespace

    void setCameraFrustumStyle(const std::shared_ptr<const core::Camera>& camera, CameraFrustumStyle style) {
        constexpr std::size_t MIN_PURGE_SIZE = 64;
        static std::size_t purge_size = MIN_PURGE_SIZE;
        auto& styles = cameraStyles();
        // Sweep only after the table doubles, so styling N cameras stays linear in N.
        if (styles.size() >= purge_size) {
            std::erase_if(styles, [](const auto& entry) { return entry.second.camera.expired(); });
            purge_size = std::max(MIN_PURGE_SIZE, styles.size() * 2);
        }
        styles[camera.get()] = {camera, style};
    }

    CameraFrustumStyle cameraFrustumStyle(const core::Camera& camera) {
        const auto& styles = cameraStyles();
        const auto it = styles.find(&camera);
        return it != styles.end() && !it->second.camera.expired() ? it->second.style : CameraFrustumStyle{};
    }

    int CameraInteractionService::pickCameraFrustum(
        lfs::rendering::RenderingEngine* const engine,
        SceneManager* const scene_manager,
        const ViewportInteractionContext& viewport_context,
        const RenderSettings& settings,
        const glm::vec2& mouse_pos,
        bool& hover_changed,
        const bool bypass_throttle) {
        hover_changed = false;

        const auto now = std::chrono::steady_clock::now();
        if (!bypass_throttle && shouldThrottlePick(now)) {
            return hovered_camera_id_;
        }
        notePick(now);

        if (!engine || !scene_manager || !viewport_context.pick_context_valid) {
            return bypass_throttle ? -1 : hovered_camera_id_;
        }

        const auto& scene = scene_manager->getScene();
        const auto cameras = scene.getVisibleCamerasCached();
        if (!cameras || cameras->empty()) {
            return -1;
        }

        const auto* panel = viewport_context.resolvePanel(mouse_pos);
        if (!panel) {
            return bypass_throttle ? -1 : hovered_camera_id_;
        }

        if (cameras != camera_snapshot_.lock()) {
            scene_transforms_ = scene.getVisibleCameraSceneTransforms();
            for (auto& transform : scene_transforms_) {
                transform = lfs::rendering::dataWorldTransformToVisualizerWorld(transform);
            }
            camera_snapshot_ = cameras;
        }

        struct PickGroup {
            std::vector<std::shared_ptr<const lfs::core::Camera>> cameras;
            std::vector<glm::mat4> transforms;
        };
        const auto disabled = settings.hide_disabled_camera_frustums
                                  ? scene.getTrainingDisabledCameraUids()
                                  : std::unordered_set<int>{};
        std::map<float, PickGroup, std::greater<float>> groups;
        for (size_t index = 0; index < cameras->size() && index < scene_transforms_.size(); ++index) {
            const auto& camera = (*cameras)[index];
            if (!camera)
                continue;
            const auto style = cameraFrustumStyle(*camera);
            if (settings.hide_disabled_camera_frustums && !style.always_visible &&
                disabled.contains(camera->uid())) {
                continue;
            }
            const float scale = style.displayScale(settings.camera_frustum_scale);
            if (!style.visible(settings.show_camera_frustums) || scale <= 0.0f)
                continue;
            auto& group = groups[scale];
            group.cameras.push_back(camera);
            group.transforms.push_back(scene_transforms_[index]);
        }

        int cam_id = -1;
        for (auto& [scale, group] : groups) {
            const lfs::rendering::CameraFrustumPickRequest request{
                .mouse_pos = mouse_pos,
                .viewport_pos = panel->viewport_pos,
                .viewport_size = panel->viewport_size,
                .viewport = panel->viewport_data,
                .scale = scale,
                .scene_transforms = std::move(group.transforms)};
            if (const auto result = engine->pickCameraFrustum(group.cameras, request);
                result && *result >= 0) {
                cam_id = *result;
                break;
            }
        }

        hover_changed = updateHoveredCamera(cam_id);
        return hovered_camera_id_;
    }

} // namespace lfs::vis
