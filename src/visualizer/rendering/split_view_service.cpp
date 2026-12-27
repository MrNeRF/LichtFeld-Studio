/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "split_view_service.hpp"
#include "core/camera.hpp"
#include "core/camera_views.hpp"
#include "core/events.hpp"
#include "render_pass.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "scene/scene_manager.hpp"
#include "viewport_request_builder.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace lfs::vis {

    namespace detail {
        [[nodiscard]] glm::mat4 currentSceneTransform(SceneManager* const scene_manager,
                                                      const int camera_uid) {
            if (!scene_manager) {
                return glm::mat4(1.0f);
            }

            const auto& scene = scene_manager->getScene();
            if (const auto transform = scene.getCameraSceneTransformByUid(camera_uid)) {
                return lfs::rendering::dataWorldTransformToVisualizerWorld(*transform);
            }

            const auto visible_nodes = scene.getNodes();
            const lfs::core::SceneNode* single_visible_point_cloud = nullptr;
            for (const auto* node : visible_nodes) {
                if (!node || node->type != lfs::core::NodeType::POINTCLOUD || !node->point_cloud) {
                    continue;
                }
                if (!scene.isNodeEffectivelyVisible(node->id)) {
                    continue;
                }
                if (single_visible_point_cloud) {
                    return lfs::rendering::dataWorldTransformToVisualizerWorld(glm::mat4(1.0f));
                }
                single_visible_point_cloud = node;
            }
            if (single_visible_point_cloud) {
                return lfs::rendering::dataWorldTransformToVisualizerWorld(
                    scene.getWorldTransform(single_visible_point_cloud->id));
            }

            const auto visible_transforms = scene.getVisibleNodeTransforms();
            return visible_transforms.empty()
                       ? glm::mat4(1.0f)
                       : lfs::rendering::dataWorldTransformToVisualizerWorld(visible_transforms[0]);
        }
    } // namespace detail

    namespace detail {

        std::optional<GTRenderCamera> buildGTRenderCamera(const lfs::core::Camera& cam,
                                                          const glm::ivec2 render_size,
                                                          const glm::mat4& scene_transform) {
            if (render_size.x <= 0 || render_size.y <= 0) {
                return std::nullopt;
            }

            auto R_tensor = cam.R().cpu();
            auto T_tensor = cam.T().cpu();
            const float* const R_data = R_tensor.ptr<float>();
            const float* const T_data = T_tensor.ptr<float>();
            if (!R_data || !T_data) {
                return std::nullopt;
            }

            const auto pose = lfs::rendering::visualizerCameraPoseFromDataWorldToCamera(
                lfs::rendering::mat3FromRowMajor3x3(R_data),
                glm::vec3(T_data[0], T_data[1], T_data[2]),
                scene_transform);

            GTRenderCamera render_camera;
            render_camera.rotation = pose.rotation;
            render_camera.translation = pose.translation;
            render_camera.equirectangular =
                cam.camera_model_type() == lfs::core::CameraModelType::EQUIRECTANGULAR;

            if (!render_camera.equirectangular) {
                float base_fx = cam.focal_x();
                float base_fy = cam.focal_y();
                float base_cx = cam.center_x();
                float base_cy = cam.center_y();
                int base_width = cam.camera_width();
                int base_height = cam.camera_height();
                if (cam.is_undistort_precomputed()) {
                    const auto& undistort = cam.undistort_params();
                    base_fx = undistort.dst_fx;
                    base_fy = undistort.dst_fy;
                    base_cx = undistort.dst_cx;
                    base_cy = undistort.dst_cy;
                    base_width = undistort.dst_width;
                    base_height = undistort.dst_height;
                }
                const float x_scale =
                    static_cast<float>(render_size.x) / static_cast<float>(std::max(base_width, 1));
                const float y_scale =
                    static_cast<float>(render_size.y) / static_cast<float>(std::max(base_height, 1));
                render_camera.intrinsics = lfs::rendering::CameraIntrinsics{
                    .focal_x = base_fx * x_scale,
                    .focal_y = base_fy * y_scale,
                    .center_x = base_cx * x_scale,
                    .center_y = base_cy * y_scale};
            }

            return render_camera;
        }

        SplitCompositeContentRect resolveSplitCompositeContentRect(
            const glm::ivec2 output_size,
            const bool letterbox,
            const glm::ivec2 content_size) {
            SplitCompositeContentRect rect{
                .x = 0,
                .y = 0,
                .width = output_size.x,
                .height = output_size.y};
            if (!letterbox || content_size.x <= 0 || content_size.y <= 0 ||
                output_size.x <= 0 || output_size.y <= 0) {
                return rect;
            }

            const float content_aspect =
                static_cast<float>(content_size.x) / static_cast<float>(content_size.y);
            const float output_aspect =
                static_cast<float>(output_size.x) / static_cast<float>(output_size.y);
            if (content_aspect > output_aspect) {
                rect.width = output_size.x;
                rect.height = std::max(
                    static_cast<int>(std::lround(static_cast<float>(output_size.x) / content_aspect)),
                    1);
                rect.x = 0;
                rect.y = std::max((output_size.y - rect.height) / 2, 0);
            } else {
                rect.height = output_size.y;
                rect.width = std::max(
                    static_cast<int>(std::lround(static_cast<float>(output_size.y) * content_aspect)),
                    1);
                rect.x = std::max((output_size.x - rect.width) / 2, 0);
                rect.y = 0;
            }
            rect.width = std::clamp(rect.width, 1, output_size.x);
            rect.height = std::clamp(rect.height, 1, output_size.y);
            return rect;
        }

        glm::ivec2 gtComparisonOutputSize(const glm::ivec2 viewport_size,
                                          const float render_scale) {
            const float gt_scale = effectiveSceneRenderScale(render_scale, 1.0f, false);
            return {
                std::max(static_cast<int>(std::lround(static_cast<float>(viewport_size.x) * gt_scale)), 1),
                std::max(static_cast<int>(std::lround(static_cast<float>(viewport_size.y) * gt_scale)), 1)};
        }

        glm::ivec2 gtComparisonPreviewSize(const lfs::core::Camera& camera,
                                           const glm::ivec2 viewport_size) {
            int base_width = camera.camera_width();
            int base_height = camera.camera_height();
            if (base_width <= 0 || base_height <= 0) {
                base_width = camera.image_width();
                base_height = camera.image_height();
            }
            if (camera.camera_model_type() != lfs::core::CameraModelType::EQUIRECTANGULAR &&
                camera.is_undistort_precomputed()) {
                const auto& undistort = camera.undistort_params();
                base_width = undistort.dst_width;
                base_height = undistort.dst_height;
            }

            base_width = std::max(base_width, 1);
            base_height = std::max(base_height, 1);
            const int bound_width = std::max(viewport_size.x, 1);
            const int bound_height = std::max(viewport_size.y, 1);
            const bool width_limited = static_cast<std::int64_t>(base_width) * bound_height >=
                                       static_cast<std::int64_t>(base_height) * bound_width;
            const int max_dimension = std::max(width_limited ? bound_width : bound_height, 1);
            if (base_width <= max_dimension && base_height <= max_dimension) {
                return {base_width, base_height};
            }
            if (base_width >= base_height) {
                return {max_dimension,
                        std::max(static_cast<int>(static_cast<std::int64_t>(max_dimension) * base_height /
                                                  base_width),
                                 1)};
            }
            return {std::max(static_cast<int>(static_cast<std::int64_t>(max_dimension) * base_width / base_height), 1),
                    max_dimension};
        }

        ResolvedGTCameraView resolveGTComparisonCameraView(
            const std::shared_ptr<lfs::core::Camera>& camera,
            const int requested_view_index,
            const bool undistort_enabled) {
            ResolvedGTCameraView result{
                .active_camera = camera,
                .active_view_index = requested_view_index};
            if (!camera) {
                return result;
            }
            if (requested_view_index >= 0) {
                if (auto resolved = lfs::core::resolve_camera_view(*camera, requested_view_index)) {
                    result.active_camera = std::move(resolved);
                }
            } else if (requested_view_index == lfs::core::events::cmd::kDefaultCameraViewIndex &&
                       undistort_enabled && lfs::core::count_camera_views(*camera) > 1) {
                if (auto resolved = lfs::core::resolve_camera_view(*camera, 0)) {
                    result.active_camera = std::move(resolved);
                    result.active_view_index = 0;
                }
            }
            return result;
        }
    } // namespace detail

    bool SplitViewService::hasValidGTContext() const {
        return gt_context_ && gt_context_->valid();
    }

    bool SplitViewService::isActive(const RenderSettings& settings) const {
        return splitViewEnabled(settings.split_view_mode);
    }

    bool SplitViewService::isGTComparisonActive(const RenderSettings& settings) const {
        return splitViewUsesGTComparison(settings.split_view_mode);
    }

    bool SplitViewService::isIndependentDualActive(const RenderSettings& settings) const {
        return splitViewUsesIndependentPanels(settings.split_view_mode);
    }

    std::optional<std::array<SplitViewPanelLayout, 2>>
    SplitViewService::panelLayouts(const RenderSettings& settings, const int total_width) const {
        if (!isIndependentDualActive(settings) || total_width <= 0) {
            return std::nullopt;
        }
        return makeSplitViewPanelLayouts(total_width, settings.split_position);
    }

    namespace {
        [[nodiscard]] SplitViewService::SavedViewportProjection captureViewportProjection(
            const RenderSettings& settings) {
            return SplitViewService::SavedViewportProjection{
                .focal_length_mm = settings.focal_length_mm,
                .equirectangular = settings.equirectangular,
                .orthographic = settings.orthographic,
                .ortho_scale = settings.ortho_scale,
            };
        }

        void applyViewportProjection(RenderSettings& settings,
                                     const SplitViewService::SavedViewportProjection& saved) {
            settings.focal_length_mm = std::isfinite(saved.focal_length_mm)
                                           ? std::clamp(saved.focal_length_mm,
                                                        lfs::rendering::MIN_FOCAL_LENGTH_MM,
                                                        lfs::rendering::MAX_FOCAL_LENGTH_MM)
                                           : lfs::rendering::DEFAULT_FOCAL_LENGTH_MM;
            settings.equirectangular = saved.equirectangular;
            settings.orthographic = saved.equirectangular ? false : saved.orthographic;
            if (lfs::rendering::isValidOrthoScale(saved.ortho_scale)) {
                settings.ortho_scale = saved.ortho_scale;
            }
            enforceProjectionBackend(settings, true);
        }
    } // namespace

    void SplitViewService::clear() {
        clearGTContext();
        pre_gt_projection_.reset();
        pre_camera_view_projection_.reset();
        pre_gt_equirectangular_ = false;
        pre_gt_show_camera_frustums_ = false;
        gt_forced_camera_frustums_off_ = false;
        focused_panel_ = SplitViewPanelId::Left;
        std::lock_guard<std::mutex> lock(info_mutex_);
        const SplitViewInfo empty_info{};
        if (current_info_ != empty_info) {
            current_info_ = empty_info;
            ++info_generation_;
        }
    }

    void SplitViewService::capturePreCameraViewProjection(const RenderSettings& settings) {
        if (isGTComparisonActive(settings) || pre_camera_view_projection_.has_value()) {
            return;
        }
        pre_camera_view_projection_ = captureViewportProjection(settings);
    }

    SplitViewService::ProjectionRestoreResult SplitViewService::restorePreCameraViewProjection(
        RenderSettings& settings) {
        if (isGTComparisonActive(settings) || !pre_camera_view_projection_.has_value()) {
            return {};
        }
        const auto saved = *pre_camera_view_projection_;
        pre_camera_view_projection_.reset();
        const bool equirect_changed = settings.equirectangular != saved.equirectangular;
        applyViewportProjection(settings, saved);
        return ProjectionRestoreResult{
            .restored = true,
            .restore_equirectangular = equirect_changed ? std::optional<bool>(settings.equirectangular) : std::nullopt,
        };
    }

    void SplitViewService::clearGTContext() {
        gt_context_.reset();
    }

    SplitViewService::ModeChangeResult SplitViewService::transitionToMode(RenderSettings& settings,
                                                                          const SplitViewMode target_mode,
                                                                          const Viewport* const primary_viewport,
                                                                          const GTExitBehavior gt_exit_behavior) {
        const SplitViewMode previous_mode = settings.split_view_mode;
        ModeChangeResult result{
            .previous_mode = previous_mode,
            .current_mode = previous_mode,
            .mode_changed = false,
            .clear_viewport_output = false,
            .render_settings_changed = false,
            .restore_equirectangular = std::nullopt,
        };

        if (previous_mode == target_mode) {
            return result;
        }

        const bool previous_gt = splitViewUsesGTComparison(previous_mode);
        const bool target_gt = splitViewUsesGTComparison(target_mode);
        if (!previous_gt && target_gt) {
            const SavedViewportProjection baseline =
                pre_camera_view_projection_.value_or(captureViewportProjection(settings));
            pre_camera_view_projection_.reset();
            pre_gt_projection_ = baseline;
            pre_gt_equirectangular_ = baseline.equirectangular;
            pre_gt_show_camera_frustums_ = settings.show_camera_frustums;
            gt_forced_camera_frustums_off_ = settings.show_camera_frustums;
            if (gt_forced_camera_frustums_off_) {
                settings.show_camera_frustums = false;
                result.render_settings_changed = true;
            }
        } else if (previous_gt && !target_gt) {
            if (gt_exit_behavior == GTExitBehavior::RestorePrevious) {
                const SavedViewportProjection restore = pre_gt_projection_.value_or(
                    SavedViewportProjection{
                        .focal_length_mm = settings.focal_length_mm,
                        .equirectangular = pre_gt_equirectangular_,
                        .orthographic = settings.orthographic,
                        .ortho_scale = settings.ortho_scale,
                    });
                applyViewportProjection(settings, restore);
                result.restore_equirectangular = settings.equirectangular;
                result.render_settings_changed = true;

                if (gt_forced_camera_frustums_off_ &&
                    settings.show_camera_frustums != pre_gt_show_camera_frustums_) {
                    settings.show_camera_frustums = pre_gt_show_camera_frustums_;
                    result.render_settings_changed = true;
                }
            }
            pre_gt_projection_.reset();
            gt_forced_camera_frustums_off_ = false;
        }

        clearGTContext();
        settings.split_view_mode = target_mode;
        result.current_mode = target_mode;
        result.mode_changed = true;
        result.clear_viewport_output = splitViewEnabled(previous_mode) && !splitViewEnabled(target_mode);

        if (splitViewUsesNodeComparison(target_mode) || splitViewUsesNodeComparison(previous_mode)) {
            settings.split_view_offset = 0;
        }
        if (splitViewUsesNodeComparison(previous_mode) && !splitViewUsesNodeComparison(target_mode)) {
            settings.split_view_left_node_id.reset();
            settings.split_view_right_node_id.reset();
        }

        if (target_mode == SplitViewMode::IndependentDual) {
            if (primary_viewport) {
                secondary_viewport_ = *primary_viewport;
            }
            // The new panel starts at the zoom the primary panel shows, which is its own
            // override when it has one.
            secondary_viewport_.ortho_scale_override =
                primary_viewport ? primary_viewport->effectiveOrthoScale(settings.ortho_scale)
                                 : lfs::rendering::sanitizeOrthoScale(settings.ortho_scale);
            focused_panel_ = SplitViewPanelId::Left;
        } else if (previous_mode == SplitViewMode::IndependentDual) {
            secondary_viewport_.ortho_scale_override.reset();
            focused_panel_ = SplitViewPanelId::Left;
        }

        return result;
    }

    SplitViewService::ModeChangeResult SplitViewService::toggleMode(RenderSettings& settings,
                                                                    const SplitViewMode target_mode,
                                                                    const Viewport* const primary_viewport) {
        const SplitViewMode next_mode =
            settings.split_view_mode == target_mode ? SplitViewMode::Disabled : target_mode;
        return transitionToMode(settings, next_mode, primary_viewport, GTExitBehavior::RestorePrevious);
    }

    SplitViewService::ModeChangeResult SplitViewService::setMode(RenderSettings& settings,
                                                                 const SplitViewMode target_mode,
                                                                 const Viewport* const primary_viewport) {
        return transitionToMode(settings, target_mode, primary_viewport, GTExitBehavior::RestorePrevious);
    }

    SplitViewService::ModeChangeResult SplitViewService::setNodeComparisonNodes(
        RenderSettings& settings,
        SceneManager* const scene_manager,
        const std::optional<int32_t> left_node_id,
        const std::optional<int32_t> right_node_id,
        const bool enter_comparison) {
        const auto sanitize = [](const std::optional<int32_t> id) -> std::optional<int32_t> {
            return (id && *id != core::NULL_NODE) ? id : std::nullopt;
        };
        const auto next_left = sanitize(left_node_id);
        const auto next_right = sanitize(right_node_id);

        const bool slots_changed = settings.split_view_left_node_id != next_left ||
                                   settings.split_view_right_node_id != next_right;
        settings.split_view_left_node_id = next_left;
        settings.split_view_right_node_id = next_right;

        ModeChangeResult result{
            .previous_mode = settings.split_view_mode,
            .current_mode = settings.split_view_mode,
            .render_settings_changed = slots_changed,
        };

        if (enter_comparison && scene_manager &&
            !splitViewUsesNodeComparison(settings.split_view_mode) &&
            resolveNodeComparisonPair(
                scene_manager->getScene(),
                settings.split_view_offset,
                settings.split_view_left_node_id,
                settings.split_view_right_node_id)
                .has_value()) {
            const auto saved_left = settings.split_view_left_node_id;
            const auto saved_right = settings.split_view_right_node_id;
            result = transitionToMode(
                settings,
                SplitViewMode::NodeComparison,
                nullptr,
                GTExitBehavior::RestorePrevious);
            settings.split_view_left_node_id = saved_left;
            settings.split_view_right_node_id = saved_right;
            result.render_settings_changed = result.render_settings_changed || slots_changed;
        } else if (splitViewUsesNodeComparison(settings.split_view_mode) && scene_manager) {
            auto revalidated = handleComparableNodesChanged(settings, scene_manager);
            revalidated.render_settings_changed = revalidated.render_settings_changed || slots_changed;
            return revalidated;
        }
        return result;
    }

    SplitViewService::ModeChangeResult SplitViewService::setNodeComparisonNode(
        RenderSettings& settings,
        SceneManager* const scene_manager,
        const SplitViewPanelId panel,
        const std::optional<int32_t> node_id,
        const bool enter_comparison) {
        const auto sanitized = (node_id && *node_id != core::NULL_NODE) ? node_id : std::nullopt;
        std::optional<int32_t> next_left = settings.split_view_left_node_id;
        std::optional<int32_t> next_right = settings.split_view_right_node_id;

        if (sanitized && scene_manager) {
            const auto current_pair = resolveNodeComparisonPair(
                scene_manager->getScene(),
                settings.split_view_offset,
                settings.split_view_left_node_id,
                settings.split_view_right_node_id);
            const std::optional<int32_t> current_left =
                current_pair && current_pair->left.node
                    ? std::optional<int32_t>(current_pair->left.node->id)
                    : next_left;
            const std::optional<int32_t> current_right =
                current_pair && current_pair->right.node
                    ? std::optional<int32_t>(current_pair->right.node->id)
                    : next_right;

            if (panel == SplitViewPanelId::Left) {
                next_left = sanitized;
                if (current_right == sanitized) {
                    next_right = (current_left && current_left != sanitized) ? current_left : std::nullopt;
                } else if (!next_right && current_right) {
                    next_right = current_right;
                }
            } else {
                next_right = sanitized;
                if (current_left == sanitized) {
                    next_left = (current_right && current_right != sanitized) ? current_right : std::nullopt;
                } else if (!next_left && current_left) {
                    next_left = current_left;
                }
            }
        } else {
            if (panel == SplitViewPanelId::Left) {
                next_left = sanitized;
            } else {
                next_right = sanitized;
            }
        }

        return setNodeComparisonNodes(settings, scene_manager, next_left, next_right, enter_comparison);
    }

    SplitViewService::ModeChangeResult SplitViewService::handleSceneLoaded(RenderSettings& settings) {
        auto result = transitionToMode(
            settings,
            isGTComparisonActive(settings) ? SplitViewMode::Disabled : settings.split_view_mode,
            nullptr,
            GTExitBehavior::RestorePrevious);
        if (!result.mode_changed && pre_camera_view_projection_.has_value()) {
            const auto restored = restorePreCameraViewProjection(settings);
            if (restored.restored) {
                result.render_settings_changed = true;
                result.restore_equirectangular = restored.restore_equirectangular;
            }
        }
        settings.split_view_left_node_id.reset();
        settings.split_view_right_node_id.reset();
        {
            std::lock_guard<std::mutex> lock(info_mutex_);
            const SplitViewInfo empty_info{};
            if (current_info_ != empty_info) {
                current_info_ = empty_info;
                ++info_generation_;
            }
        }
        clearGTContext();
        return result;
    }

    SplitViewService::ModeChangeResult SplitViewService::handleSceneCleared(RenderSettings& settings) {
        auto result = transitionToMode(
            settings,
            SplitViewMode::Disabled,
            nullptr,
            GTExitBehavior::RestorePrevious);
        if (!result.mode_changed && pre_camera_view_projection_.has_value()) {
            const auto restored = restorePreCameraViewProjection(settings);
            if (restored.restored) {
                result.render_settings_changed = true;
                result.restore_equirectangular = restored.restore_equirectangular;
            }
        }
        clear();
        settings.split_view_offset = 0;
        settings.split_view_left_node_id.reset();
        settings.split_view_right_node_id.reset();
        result.current_mode = SplitViewMode::Disabled;
        result.clear_viewport_output = result.clear_viewport_output || splitViewEnabled(result.previous_mode);
        return result;
    }

    SplitViewService::ModeChangeResult SplitViewService::handleComparableNodesChanged(
        RenderSettings& settings,
        SceneManager* scene_manager) {
        if (!scene_manager) {
            return {};
        }

        const auto& scene = scene_manager->getScene();
        const auto is_valid_pinned = [&scene](const std::optional<int32_t> id) {
            if (!id || *id == core::NULL_NODE) {
                return true;
            }
            const auto* const node = scene.getNodeById(*id);
            return node && isNodeComparable(scene, *node);
        };

        bool pruned = false;
        if (!is_valid_pinned(settings.split_view_left_node_id)) {
            settings.split_view_left_node_id.reset();
            pruned = true;
        }
        if (!is_valid_pinned(settings.split_view_right_node_id)) {
            settings.split_view_right_node_id.reset();
            pruned = true;
        }

        if (!splitViewUsesNodeComparison(settings.split_view_mode)) {
            return {.previous_mode = settings.split_view_mode,
                    .current_mode = settings.split_view_mode,
                    .render_settings_changed = pruned};
        }

        if (resolveNodeComparisonPair(
                scene,
                settings.split_view_offset,
                settings.split_view_left_node_id,
                settings.split_view_right_node_id)
                .has_value()) {
            return {.previous_mode = settings.split_view_mode,
                    .current_mode = settings.split_view_mode,
                    .render_settings_changed = pruned};
        }

        auto result = transitionToMode(
            settings,
            SplitViewMode::Disabled,
            nullptr,
            GTExitBehavior::PreserveCurrent);
        settings.split_view_offset = 0;
        settings.split_view_left_node_id.reset();
        settings.split_view_right_node_id.reset();
        return result;
    }

    void SplitViewService::advanceSplitOffset(RenderSettings& settings) {
        settings.split_view_left_node_id.reset();
        settings.split_view_right_node_id.reset();
        ++settings.split_view_offset;
    }

    SplitViewInfo SplitViewService::getInfo() const {
        std::lock_guard<std::mutex> lock(info_mutex_);
        return current_info_;
    }

    std::optional<SplitViewInfo> SplitViewService::getInfoIfChanged(std::uint64_t& generation) const {
        std::lock_guard<std::mutex> lock(info_mutex_);
        if (generation == info_generation_) {
            return std::nullopt;
        }
        generation = info_generation_;
        return current_info_;
    }

    void SplitViewService::updateInfo(const FrameResources& resources) {
        std::lock_guard<std::mutex> lock(info_mutex_);
        const SplitViewInfo next_info = resources.split_view_executed ? resources.split_info : SplitViewInfo{};
        if (current_info_ != next_info) {
            current_info_ = next_info;
            ++info_generation_;
        }
    }

} // namespace lfs::vis
