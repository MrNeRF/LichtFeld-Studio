/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "viewport_request_builder.hpp"
#include "core/camera.hpp"
#include "core/camera_lens_geometry.hpp"
#include "core/collision.hpp"
#include "core/editor_context.hpp"
#include "frustum_depth_coverage.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/model_renderability.hpp"
#include "scene/scene_manager.hpp"
#include "temporal_frame_tracker.hpp"
#if LFS_BUILD_TRAINER
#include "training/trainer.hpp"
#endif
#include "core/training_manager.hpp"
#include <algorithm>
#include <array>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace lfs::vis {

    namespace {
        [[nodiscard]] bool trainerInitialized([[maybe_unused]] const FrameContext& ctx) {
#if LFS_BUILD_TRAINER
            const auto* const manager = ctx.scene_manager ? ctx.scene_manager->getTrainerManager() : nullptr;
            const auto* const trainer = manager ? manager->getTrainer() : nullptr;
            return trainer && trainer->isInitialized();
#else
            return false;
#endif
        }

        // Pose refinement moves the cameras, and so their frustums, while training runs.
        // The parameter can be edited mid-run without stopping the refinement, so the
        // manager's record of how the run was initialized counts as well.
        [[nodiscard]] bool trainingMovesCameras(const FrameContext& ctx) {
            if (!ctx.training_active)
                return false;
            const auto* const tm = ctx.scene_manager ? ctx.scene_manager->getTrainerManager() : nullptr;
            if (!tm || !tm->isRunning())
                return false;
            if (tm->isPoseOptimizationActive())
                return true;
#if LFS_BUILD_TRAINER
            return trainerInitialized(ctx) && tm->getTrainer()->getParams().optimization.pose_opt;
#else
            return false;
#endif
        }

        // Callers exclude frames for which trainingMovesCameras() holds.
        [[nodiscard]] std::vector<uint32_t> frustumDepthSampleMask(
            const FrameContext& ctx, const lfs::rendering::FrameView& view) {
            // Offscreen/custom projections retain full exact depth.
            if (!ctx.scene_manager || !ctx.viewport_region || view.orthographic || ctx.settings.equirectangular ||
                ctx.viewport_region->width <= 0 || ctx.viewport_region->height <= 0 ||
                view.subregion_full_size != glm::ivec2(0) || view.size.x <= 0 || view.size.y <= 0)
                return {};
            const auto& scene = ctx.scene_manager->getScene();
            const auto cameras_snapshot = scene.getVisibleCamerasCached();
            const auto& cameras = *cameras_snapshot;
            auto transforms = ctx.scene_state.camera_scene_transforms;
            if (transforms.size() != cameras.size()) {
                transforms = scene.getVisibleCameraSceneTransforms();
                if (transforms.size() != cameras.size())
                    transforms.assign(cameras.size(), glm::mat4(1));
                for (auto& transform : transforms)
                    transform = lfs::rendering::dataWorldTransformToVisualizerWorld(transform);
            }
            struct Cache {
                const lfs::core::Scene* scene = nullptr;
                uint64_t generation = 0, camera_generation = 0;
                bool training_active = false, trainer_initialized = false;
                float scale = 0;
                std::vector<std::weak_ptr<const lfs::core::Camera>> cameras;
                std::vector<glm::mat4> transforms;
                std::vector<std::array<glm::vec3, 5>> points;
                std::vector<std::vector<glm::vec3>> lens_bounds;
                bool full = false;
            };
            // Camera extrinsics may be on the GPU. Rebuild only when the scene
            // or calibration changes, not every time the viewer camera moves.
            // Training steps advance the render generation without moving a
            // camera, so it does not invalidate the cache while training.
            static thread_local Cache cache;
            const float scale = ctx.settings.camera_frustum_scale;
            const bool trainer_initialized = trainerInitialized(ctx);
            if (cache.scene != &scene || cache.training_active != ctx.training_active ||
                cache.trainer_initialized != trainer_initialized ||
                (!ctx.training_active && cache.generation != scene.renderGeneration()) ||
                cache.camera_generation != scene.cameraListGeneration() || cache.scale != scale ||
                cache.cameras.size() != cameras.size() ||
                !std::equal(cache.cameras.begin(), cache.cameras.end(), cameras.begin(),
                            [](const auto& cached, const auto& camera) { return cached.lock() == camera; }) ||
                cache.transforms != transforms) {
                cache = {.scene = &scene, .generation = scene.renderGeneration(), .camera_generation = scene.cameraListGeneration(), .training_active = ctx.training_active, .trainer_initialized = trainer_initialized, .scale = scale, .cameras = {}, .transforms = transforms, .points = {}, .lens_bounds = {}};
                cache.cameras.assign(cameras.begin(), cameras.end());
                for (size_t i = 0; i < cameras.size(); ++i) {
                    if (!cameras[i] || scale <= 0)
                        continue;
                    const auto& camera = *cameras[i];
                    const auto model_type = camera.camera_model_type();
                    const bool requires_fov =
                        model_type != lfs::core::CameraModelType::EQUIRECTANGULAR &&
                        model_type != lfs::core::CameraModelType::ORTHO;
                    if (camera.camera_width() <= 0 || camera.camera_height() <= 0 ||
                        (requires_fov && camera.FoVy() <= 0))
                        continue;
                    auto r = camera.R();
                    auto t = camera.T();
                    if (!r.is_valid() || !t.is_valid() || r.numel() < 9 || t.numel() < 3 ||
                        r.dtype() != lfs::core::DataType::Float32 || t.dtype() != lfs::core::DataType::Float32) {
                        cache.full = true;
                        break;
                    }
                    const auto host_r = r.cpu().contiguous();
                    const auto host_t = t.cpu().contiguous();
                    glm::mat4 world_to_camera(1);
                    for (int row = 0; row < 3; ++row) {
                        for (int col = 0; col < 3; ++col)
                            world_to_camera[col][row] = host_r.ptr<float>()[row * 3 + col];
                        world_to_camera[3][row] = host_t.ptr<float>()[row];
                    }
                    const auto vis_c2w = transforms[i] * glm::inverse(world_to_camera) *
                                         lfs::rendering::DATA_TO_VISUALIZER_CAMERA_AXES_4;
                    const auto lens_spec = lfs::core::computeCameraLensSpec(camera);
                    const auto lens_model = lfs::core::cameraLensModelMatrix(lens_spec, vis_c2w, scale);
                    if (lens_spec.shape == lfs::core::CameraLensShape::Pinhole) {
                        std::array<glm::vec3, 5> points{
                            glm::vec3(0.0f),
                            {-0.5f, -0.5f, -1.0f},
                            {0.5f, -0.5f, -1.0f},
                            {0.5f, 0.5f, -1.0f},
                            {-0.5f, 0.5f, -1.0f}};
                        for (auto& point : points)
                            point = glm::vec3(lens_model * glm::vec4(point, 1.0f));
                        cache.points.push_back(points);
                    } else {
                        auto bound_pts = lfs::core::cameraLensBoundPointsLocal(lens_spec);
                        const float arrow_z = lens_spec.shape == lfs::core::CameraLensShape::Orthographic
                                                  ? -1.6f
                                                  : -lens_spec.radius * 1.55f;
                        bound_pts.emplace_back(0.0f, 0.0f, arrow_z);
                        for (auto& point : bound_pts)
                            point = glm::vec3(lens_model * glm::vec4(point, 1.0f));
                        cache.lens_bounds.push_back(std::move(bound_pts));
                    }
                }
            }
            if (cache.full)
                return {};
            // Visible line radius is 0.75 + 1.0 AA pixels; four render pixels
            // also cover bilinear depth neighbours and projection rounding.
            const float pixel_scale = std::max({1.0f, ctx.settings.render_scale,
                                                view.size.x / ctx.viewport_region->width,
                                                view.size.y / ctx.viewport_region->height});
            FrustumDepthCoverage coverage(view.size, 4.0f * pixel_scale);
            const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(view.size, view.focal_length_mm);
            const auto project = [&](glm::vec3 p) {
                return glm::vec2(view.size) * 0.5f + glm::vec2(p.x, -p.y) *
                                                         glm::vec2(fx, fy) / -p.z;
            };
            constexpr int edges[][2] = {{0, 1}, {0, 2}, {0, 3}, {0, 4}, {1, 2}, {2, 3}, {3, 4}, {4, 1}};
            constexpr float near_z = -1e-4f;
            for (auto points : cache.points) {
                if (glm::distance(points[0], view.translation) < scale * 0.1f)
                    continue;
                bool quad_visible = true;
                std::array<glm::vec2, 4> projected;
                for (size_t i = 0; i < points.size(); ++i) {
                    auto& point = points[i];
                    point = glm::transpose(view.rotation) * (point - view.translation);
                    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
                        return {}; // Invalid projection: retain the full-depth contract.
                    if (i > 0) {
                        quad_visible &= point.z < near_z;
                        if (point.z < near_z) {
                            const auto p = project(point);
                            if (!std::isfinite(p.x) || !std::isfinite(p.y))
                                return {};
                            projected[i - 1] = p;
                        }
                    }
                }
                // Include the image plane even while its thumbnail is loading.
                if (quad_visible)
                    coverage.quad(projected);
                for (const auto& edge : edges) {
                    auto a = points[edge[0]], b = points[edge[1]];
                    if (a.z >= near_z && b.z >= near_z)
                        continue;
                    if (a.z >= near_z) {
                        a = glm::mix(a, b, (near_z - a.z) / (b.z - a.z));
                        a.z = near_z;
                    } else if (b.z >= near_z) {
                        b = glm::mix(b, a, (near_z - b.z) / (a.z - b.z));
                        b.z = near_z;
                    }
                    const auto pa = project(a), pb = project(b);
                    if (!std::isfinite(pa.x) || !std::isfinite(pa.y) || !std::isfinite(pb.x) || !std::isfinite(pb.y))
                        return {};
                    coverage.line(pa, pb);
                }
            }
            for (const auto& bound_pts : cache.lens_bounds) {
                if (bound_pts.empty())
                    continue;
                if (glm::distance(bound_pts[0], view.translation) < scale * 0.1f)
                    continue;
                glm::vec2 smin(std::numeric_limits<float>::max());
                glm::vec2 smax(std::numeric_limits<float>::lowest());
                bool any_in_front = false;
                bool any_behind = false;
                for (const auto& world_pt : bound_pts) {
                    const glm::vec3 p = glm::transpose(view.rotation) * (world_pt - view.translation);
                    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                        return {};
                    if (p.z >= near_z) {
                        any_behind = true;
                        continue;
                    }
                    any_in_front = true;
                    const glm::vec2 sp = project(p);
                    if (!std::isfinite(sp.x) || !std::isfinite(sp.y))
                        return {};
                    smin = glm::min(smin, sp);
                    smax = glm::max(smax, sp);
                }
                if (any_in_front && any_behind)
                    return {}; // Camera straddles near plane: retain full depth safely.
                if (any_in_front) {
                    coverage.quad({{
                        {smin.x, smin.y},
                        {smax.x, smin.y},
                        {smax.x, smax.y},
                        {smin.x, smax.y},
                    }});
                }
            }
            return coverage.take();
        }

        [[nodiscard]] bool panelMatches(const std::optional<SplitViewPanelId> preview_panel,
                                        const std::optional<SplitViewPanelId> render_panel) {
            return !preview_panel || !render_panel || *preview_panel == *render_panel;
        }

        const core::Scene* pointCloudCropScene(const FrameContext& ctx, const core::Scene* override_scene = nullptr) {
            return override_scene ? override_scene : ctx.scene_manager ? &ctx.scene_manager->getScene()
                                                                       : nullptr;
        }

        // Every crop filters a point-cloud display except an ROI: the dataset point cloud's primary
        // volume before training, or the one bound to the training model.
        [[nodiscard]] bool isRoiVolume(const core::Scene& scene, const core::NodeId id) {
            const auto* node = scene.getNodeById(id);
            return node && (isPointCloudRoi(scene, *node) || isTrainingRoi(scene, *node));
        }

        template <typename Volume>
        bool isPointCloudCropFilter(const Volume& volume, const core::Scene* scene) {
            if (!volume.data)
                return false;
            if (volume.data->role == core::CropRole::Secondary)
                return true;
            return scene && !isRoiVolume(*scene, volume.node_id);
        }

        [[nodiscard]] const lfs::core::Scene::RenderableCropBox* findEnabledPointCloudCropBox(
            const std::vector<lfs::core::Scene::RenderableCropBox>& cropboxes,
            const core::NodeId node_id, const core::Scene* scene) {
            if (node_id == core::NULL_NODE) {
                return nullptr;
            }
            for (const auto& cb : cropboxes) {
                if (cb.node_id == node_id && isPointCloudCropFilter(cb, scene) && cb.data->enabled) {
                    return &cb;
                }
            }
            return nullptr;
        }
        [[nodiscard]] const lfs::core::Scene::RenderableCropBox* singleEnabledCropBox(
            const std::vector<lfs::core::Scene::RenderableCropBox>& cropboxes, const core::Scene* scene) {
            const lfs::core::Scene::RenderableCropBox* selected = nullptr;
            for (const auto& cb : cropboxes) {
                if (!isPointCloudCropFilter(cb, scene) || !cb.data->enabled || !cb.parent_effectively_visible) {
                    continue;
                }
                if (selected) {
                    return nullptr;
                }
                selected = &cb;
            }
            return selected;
        }

        [[nodiscard]] const lfs::core::Scene::RenderableEllipsoid* findEnabledPointCloudEllipsoid(
            const std::vector<lfs::core::Scene::RenderableEllipsoid>& ellipsoids,
            const core::NodeId node_id, const core::Scene* scene) {
            if (node_id == core::NULL_NODE) {
                return nullptr;
            }
            for (const auto& el : ellipsoids) {
                if (el.node_id == node_id && isPointCloudCropFilter(el, scene) && el.data->enabled) {
                    return &el;
                }
            }
            return nullptr;
        }
        [[nodiscard]] const lfs::core::Scene::RenderableEllipsoid* singleEnabledEllipsoid(
            const std::vector<lfs::core::Scene::RenderableEllipsoid>& ellipsoids, const core::Scene* scene) {
            const lfs::core::Scene::RenderableEllipsoid* selected = nullptr;
            for (const auto& el : ellipsoids) {
                if (!isPointCloudCropFilter(el, scene) || !el.data->enabled || !el.parent_effectively_visible) {
                    continue;
                }
                if (selected) {
                    return nullptr;
                }
                selected = &el;
            }
            return selected;
        }

        [[nodiscard]] const lfs::core::Scene::RenderableCropBox* activePointCloudCropBoxFilter(const FrameContext& ctx, const core::Scene* scene) {
            const auto& cropboxes = ctx.scene_state.cropboxes;
            const core::NodeId selected_cropbox_id =
                ctx.scene_manager ? ctx.scene_manager->getSelectedNodeCropBoxId() : core::NULL_NODE;
            if (const auto* const cb = findEnabledPointCloudCropBox(cropboxes, selected_cropbox_id, scene)) {
                return cb;
            }

            const auto selected_idx = ctx.scene_state.selected_cropbox_index;
            if (selected_idx >= 0) {
                const size_t idx = static_cast<size_t>(selected_idx);
                if (idx < cropboxes.size() && isPointCloudCropFilter(cropboxes[idx], scene) && cropboxes[idx].data->enabled) {
                    return &cropboxes[idx];
                }
            }

            return singleEnabledCropBox(cropboxes, scene);
        }
        [[nodiscard]] const lfs::core::Scene::RenderableEllipsoid* activePointCloudEllipsoidFilter(const FrameContext& ctx, const core::Scene* scene) {
            const auto& ellipsoids = ctx.scene_state.ellipsoids;
            const core::NodeId selected_ellipsoid_id =
                ctx.scene_manager ? ctx.scene_manager->getSelectedNodeEllipsoidId() : core::NULL_NODE;
            if (const auto* const el = findEnabledPointCloudEllipsoid(ellipsoids, selected_ellipsoid_id, scene)) {
                return el;
            }

            return singleEnabledEllipsoid(ellipsoids, scene);
        }
        [[nodiscard]] const lfs::core::Scene::RenderableCropPolygon* activePointCloudCropPolygonFilter(
            const FrameContext& ctx, const core::Scene* scene) {
            const core::NodeId selected_polygon_id =
                ctx.scene_manager ? ctx.scene_manager->getSelectedNodeCropPolygonId() : core::NULL_NODE;
            const lfs::core::Scene::RenderableCropPolygon* single = nullptr;
            bool several = false;
            for (const auto& polygon : ctx.scene_state.crop_polygons) {
                if (!isPointCloudCropFilter(polygon, scene) || !polygon.data->enabled)
                    continue;
                if (selected_polygon_id != core::NULL_NODE && polygon.node_id == selected_polygon_id)
                    return &polygon;
                if (!polygon.parent_effectively_visible)
                    continue;
                several = several || single;
                single = &polygon;
            }

            if (several) {
                return nullptr;
            }
            return single;
        }
        void upsertScopedCropBox(std::vector<lfs::rendering::GaussianScopedBoxFilter>& filters,
                                 lfs::rendering::GaussianScopedBoxFilter filter) {
            if (filter.parent_node_index < 0) {
                return;
            }
            for (auto& existing : filters) {
                if (existing.parent_node_index == filter.parent_node_index) {
                    existing = std::move(filter);
                    return;
                }
            }
            filters.push_back(std::move(filter));
        }

        // The crop tool previews its pending bounds with the inverse of the edited volume, read from the scene
        // state so Invert and undo show at once. Only the gizmo owner's volumes count: the previewed one, else
        // its only enabled one on a visible node. An ambiguous owner is not inverted, so another owner's inverse
        // is never borrowed.
        template <typename Volume>
        bool editedCropInverse(const std::vector<Volume>& volumes, const core::NodeId previewed, const int parent,
                               const core::Scene* point_cloud_scene = nullptr) {
            const Volume* candidate = nullptr;
            int enabled = 0;
            for (const auto& volume : volumes) {
                if (!volume.data || volume.parent_node_index != parent ||
                    (point_cloud_scene && !isPointCloudCropFilter(volume, point_cloud_scene)))
                    continue;
                if (previewed != core::NULL_NODE && volume.node_id == previewed)
                    return volume.data->inverse;
                // Hidden nodes share the point clouds' owner index -1.
                if (volume.data->enabled && volume.parent_effectively_visible) {
                    candidate = &volume;
                    ++enabled;
                }
            }
            return enabled == 1 && candidate->data->inverse;
        }

        // The bound training ROI bounds training only; it never crops the model in the viewport.
        bool isTrainingRoiVolume(const FrameContext& ctx, const core::NodeId id) {
            if (!ctx.scene_manager)
                return false;
            const auto& scene = ctx.scene_manager->getScene();
            const auto* node = scene.getNodeById(id);
            return node && isTrainingRoi(scene, *node);
        }

        // The volume a live preview edits, as its publisher named it. The selection need not be that volume, so
        // it only stands in for a preview published without one.
        core::NodeId previewedCropBox(const FrameContext& ctx) {
            if (ctx.gizmo.cropbox_node_id != core::NULL_NODE || !ctx.scene_manager)
                return ctx.gizmo.cropbox_node_id;
            return ctx.scene_manager->getSelectedNodeCropBoxId();
        }
        core::NodeId previewedEllipsoid(const FrameContext& ctx) {
            if (ctx.gizmo.ellipsoid_node_id != core::NULL_NODE || !ctx.scene_manager)
                return ctx.gizmo.ellipsoid_node_id;
            return ctx.scene_manager->getSelectedNodeEllipsoidId();
        }
        core::NodeId previewedCropPolygon(const FrameContext& ctx) {
            if (ctx.gizmo.crop_polygon_node_id != core::NULL_NODE || !ctx.scene_manager)
                return ctx.gizmo.crop_polygon_node_id;
            return ctx.scene_manager->getSelectedNodeCropPolygonId();
        }

        void applyGaussianCropBox(lfs::rendering::GaussianFilterState& filters, const FrameContext& ctx) {
            for (const auto& cb : ctx.scene_state.cropboxes) {
                if (!cb.data || !cb.data->enabled || cb.parent_node_index < 0 ||
                    isTrainingRoiVolume(ctx, cb.node_id)) {
                    continue;
                }
                filters.crop_regions.push_back(lfs::rendering::GaussianScopedBoxFilter{
                    .bounds =
                        {.min = cb.data->min,
                         .max = cb.data->max,
                         .transform = glm::inverse(cb.world_transform)},
                    .inverse = cb.data->inverse,
                    .desaturate = ctx.settings.desaturate_cropping,
                    .parent_node_index = cb.parent_node_index});
            }

            if (ctx.gizmo.cropbox_active && ctx.gizmo.cropbox_affects_render &&
                ctx.gizmo.cropbox_parent_node_index >= 0 &&
                !isTrainingRoiVolume(ctx, previewedCropBox(ctx))) {
                upsertScopedCropBox(filters.crop_regions,
                                    lfs::rendering::GaussianScopedBoxFilter{
                                        .bounds =
                                            {.min = ctx.gizmo.cropbox_min,
                                             .max = ctx.gizmo.cropbox_max,
                                             .transform = glm::inverse(ctx.gizmo.cropbox_transform)},
                                        .inverse = editedCropInverse(
                                            ctx.scene_state.cropboxes,
                                            previewedCropBox(ctx),
                                            ctx.gizmo.cropbox_parent_node_index),
                                        .desaturate = ctx.settings.desaturate_cropping,
                                        .parent_node_index = ctx.gizmo.cropbox_parent_node_index});
            }

            if (!filters.crop_regions.empty()) {
                filters.crop_region = filters.crop_regions.front();
            }
        }
        // The crop tool previews its pending edit on a point cloud only for a volume that filters it:
        // an ROI, the previewed one or the edited owner's, bounds training and never hides points. With no
        // previewed volume, one on a hidden node does not count as the owner's.
        template <typename Volume>
        bool liveCropPreviewEnabled(const std::vector<Volume>& volumes, core::NodeId previewed, int parent,
                                    const core::Scene* scene) {
            bool excluded = false;
            for (const auto& volume : volumes) {
                if (previewed >= 0 ? volume.node_id == previewed : volume.parent_node_index == parent) {
                    if (isPointCloudCropFilter(volume, scene) && (previewed >= 0 || volume.parent_effectively_visible))
                        return true;
                    if (previewed >= 0)
                        return false;
                    excluded = true;
                }
            }
            return !excluded;
        }
        void applyPointCloudCropVolume(lfs::rendering::PointCloudFilterState& filters, const FrameContext& ctx,
                                       const core::Scene* override_scene = nullptr) {
            const auto* scene = pointCloudCropScene(ctx, override_scene);
            if (ctx.gizmo.cropbox_active && ctx.gizmo.cropbox_affects_render &&
                liveCropPreviewEnabled(ctx.scene_state.cropboxes, previewedCropBox(ctx), ctx.gizmo.cropbox_parent_node_index, scene)) {
                filters.crop_box = lfs::rendering::BoundingBox{
                    .min = ctx.gizmo.cropbox_min,
                    .max = ctx.gizmo.cropbox_max,
                    .transform = glm::inverse(ctx.gizmo.cropbox_transform)};
                filters.crop_ellipsoid.reset();
                filters.crop_polygon.reset();
                filters.crop_inverse = editedCropInverse(
                    ctx.scene_state.cropboxes,
                    previewedCropBox(ctx),
                    ctx.gizmo.cropbox_parent_node_index, scene);
                filters.crop_desaturate = ctx.settings.desaturate_cropping;
                return;
            }

            if (ctx.gizmo.ellipsoid_active && ctx.gizmo.ellipsoid_affects_render &&
                liveCropPreviewEnabled(ctx.scene_state.ellipsoids, previewedEllipsoid(ctx), ctx.gizmo.ellipsoid_parent_node_index, scene)) {
                filters.crop_ellipsoid = lfs::rendering::Ellipsoid{
                    .radii = ctx.gizmo.ellipsoid_radii,
                    .transform = glm::inverse(ctx.gizmo.ellipsoid_transform)};
                filters.crop_box.reset();
                filters.crop_polygon.reset();
                filters.crop_inverse = editedCropInverse(
                    ctx.scene_state.ellipsoids,
                    previewedEllipsoid(ctx),
                    ctx.gizmo.ellipsoid_parent_node_index, scene);
                filters.crop_desaturate = ctx.settings.desaturate_cropping;
                return;
            }

            const auto* const polygon = activePointCloudCropPolygonFilter(ctx, scene);
            // The crop tool previews its pending transform; the polygon keeps its own inverse, as for splats.
            if (ctx.gizmo.crop_polygon_active && ctx.gizmo.crop_polygon_affects_render &&
                liveCropPreviewEnabled(ctx.scene_state.crop_polygons, previewedCropPolygon(ctx), ctx.gizmo.crop_polygon_parent_node_index, scene) &&
                !ctx.gizmo.crop_polygon_vertices.empty()) {
                filters.crop_polygon = lfs::rendering::CropPolygon{
                    .vertices = ctx.gizmo.crop_polygon_vertices,
                    .half_depth = ctx.gizmo.crop_polygon_half_depth,
                    .transform = glm::inverse(ctx.gizmo.crop_polygon_transform)};
                filters.crop_box.reset();
                filters.crop_ellipsoid.reset();
                filters.crop_inverse = editedCropInverse(
                    ctx.scene_state.crop_polygons, previewedCropPolygon(ctx), ctx.gizmo.crop_polygon_parent_node_index,
                    scene);
                filters.crop_desaturate = ctx.settings.desaturate_cropping;
                return;
            }

            if (const auto* const cb = activePointCloudCropBoxFilter(ctx, scene)) {
                filters.crop_box = lfs::rendering::BoundingBox{
                    .min = cb->data->min,
                    .max = cb->data->max,
                    .transform = glm::inverse(cb->world_transform)};
                filters.crop_ellipsoid.reset();
                filters.crop_polygon.reset();
                filters.crop_inverse = cb->data->inverse;
                filters.crop_desaturate = ctx.settings.desaturate_cropping;
                return;
            }

            if (const auto* const el = activePointCloudEllipsoidFilter(ctx, scene)) {
                filters.crop_ellipsoid = lfs::rendering::Ellipsoid{
                    .radii = el->data->radii,
                    .transform = glm::inverse(el->world_transform)};
                filters.crop_box.reset();
                filters.crop_polygon.reset();
                filters.crop_inverse = el->data->inverse;
                filters.crop_desaturate = ctx.settings.desaturate_cropping;
                return;
            }

            if (!polygon) {
                return;
            }
            filters.crop_polygon = lfs::rendering::CropPolygon{
                .vertices = polygon->data->vertices,
                .half_depth = polygon->data->half_depth,
                .transform = glm::inverse(polygon->world_transform)};
            filters.crop_box.reset();
            filters.crop_ellipsoid.reset();
            filters.crop_inverse = polygon->data->inverse;
            filters.crop_desaturate = ctx.settings.desaturate_cropping;
        }

        void upsertScopedEllipsoid(std::vector<lfs::rendering::GaussianScopedEllipsoidFilter>& filters,
                                   lfs::rendering::GaussianScopedEllipsoidFilter filter) {
            if (filter.parent_node_index < 0) {
                return;
            }
            for (auto& existing : filters) {
                if (existing.parent_node_index == filter.parent_node_index) {
                    existing = std::move(filter);
                    return;
                }
            }
            filters.push_back(std::move(filter));
        }

        void applyGaussianEllipsoid(lfs::rendering::GaussianFilterState& filters, const FrameContext& ctx) {
            for (const auto& el : ctx.scene_state.ellipsoids) {
                if (!el.data || !el.data->enabled || el.parent_node_index < 0) {
                    continue;
                }
                filters.ellipsoid_regions.push_back(lfs::rendering::GaussianScopedEllipsoidFilter{
                    .bounds =
                        {.radii = el.data->radii,
                         .transform = glm::inverse(el.world_transform)},
                    .inverse = el.data->inverse,
                    .desaturate = ctx.settings.desaturate_cropping,
                    .parent_node_index = el.parent_node_index});
            }

            if (ctx.gizmo.ellipsoid_active && ctx.gizmo.ellipsoid_affects_render &&
                ctx.gizmo.ellipsoid_parent_node_index >= 0) {
                upsertScopedEllipsoid(filters.ellipsoid_regions,
                                      lfs::rendering::GaussianScopedEllipsoidFilter{
                                          .bounds =
                                              {.radii = ctx.gizmo.ellipsoid_radii,
                                               .transform = glm::inverse(ctx.gizmo.ellipsoid_transform)},
                                          .inverse = editedCropInverse(
                                              ctx.scene_state.ellipsoids,
                                              previewedEllipsoid(ctx),
                                              ctx.gizmo.ellipsoid_parent_node_index),
                                          .desaturate = ctx.settings.desaturate_cropping,
                                          .parent_node_index = ctx.gizmo.ellipsoid_parent_node_index});
            }

            if (!filters.ellipsoid_regions.empty()) {
                filters.ellipsoid_region = filters.ellipsoid_regions.front();
            }
        }
        void applyGaussianCropPolygon(lfs::rendering::GaussianFilterState& filters, const FrameContext& ctx) {
            const auto filter_for = [&](const std::vector<glm::vec2>& vertices, const float half_depth,
                                        const glm::mat4& world_transform, const bool inverse,
                                        const int parent_node_index) {
                return lfs::rendering::GaussianScopedCropPolygonFilter{
                    .bounds = {.vertices = vertices,
                               .half_depth = half_depth,
                               .transform = glm::inverse(world_transform)},
                    .inverse = inverse,
                    .desaturate = ctx.settings.desaturate_cropping,
                    .parent_node_index = parent_node_index};
            };
            auto& regions = filters.crop_polygon_regions;
            for (const auto& polygon : ctx.scene_state.crop_polygons) {
                if (!polygon.data || !polygon.data->enabled || polygon.parent_node_index < 0 ||
                    isTrainingRoiVolume(ctx, polygon.node_id)) {
                    continue;
                }
                regions.push_back(filter_for(polygon.data->vertices, polygon.data->half_depth,
                                             polygon.world_transform, polygon.data->inverse,
                                             polygon.parent_node_index));
            }

            // The crop tool previews its pending transform during a drag.
            if (ctx.gizmo.crop_polygon_active && ctx.gizmo.crop_polygon_affects_render &&
                ctx.gizmo.crop_polygon_parent_node_index >= 0 && !ctx.gizmo.crop_polygon_vertices.empty() &&
                !isTrainingRoiVolume(ctx, previewedCropPolygon(ctx))) {
                auto live = filter_for(ctx.gizmo.crop_polygon_vertices, ctx.gizmo.crop_polygon_half_depth,
                                       ctx.gizmo.crop_polygon_transform, false,
                                       ctx.gizmo.crop_polygon_parent_node_index);
                const auto existing = std::find_if(regions.begin(), regions.end(), [&](const auto& region) {
                    return region.parent_node_index == live.parent_node_index;
                });
                if (existing != regions.end()) {
                    live.inverse = existing->inverse;
                    *existing = std::move(live);
                } else {
                    regions.push_back(std::move(live));
                }
            }
        }
        // The depth filter as [near, far] along the view plus its screen window, shared by the
        // Gaussian and point-cloud requests so both modes show the same filtered geometry.
        // GT comparison suspends its render effect (dim, hide, containment and the drag preview);
        // the settings are never changed, so all of it returns when the comparison ends.
        template <typename Filters>
        void applyDepthFilter(Filters& filters, const FrameContext& ctx) {
            const auto& settings = ctx.settings;
            if (!settings.depth_filter_enabled || splitViewUsesGTComparison(settings.split_view_mode))
                return;
            filters.view_volume = lfs::rendering::BoundingBox{
                .min = settings.depth_filter_min,
                .max = settings.depth_filter_max,
                .transform = settings.depth_filter_transform.inv().toMat4()};
            filters.screen_window = lfs::rendering::SelectionScreenWindow{
                .scale_x = settings.depth_filter_scale_x,
                .scale_y = settings.depth_filter_scale_y,
                .offset_x = settings.depth_filter_offset_x,
                .offset_y = settings.depth_filter_offset_y,
                .drag_preview = ctx.depth_window_drag_preview};
            filters.cull_outside_view_volume = settings.depth_filter_viz_mode == 2;
            filters.dim_outside_view_volume = settings.depth_filter_viz_mode == 1;
        }

        void populateSelectionColors(
            std::array<glm::vec4, lfs::rendering::kSelectionColorTableCount>& colors,
            const FrameContext& ctx) {
            colors[0] = glm::vec4(ctx.settings.selection_color_center_marker, 1.0f);
            colors[lfs::rendering::kSelectionPreviewColorIndex] =
                glm::vec4(ctx.settings.selection_color_preview, 1.0f);
            if (!ctx.scene_manager)
                return;

            const auto& scene = ctx.scene_manager->getScene();
            for (const auto& group : scene.getSelectionGroups()) {
                const auto index = static_cast<std::size_t>(group.id);
                if (index < lfs::rendering::kSelectionGroupColorCount) {
                    colors[index] = glm::vec4(group.color, 1.0f);
                }
            }
            if (const auto* const active_group = scene.getSelectionGroup(scene.getActiveSelectionGroup())) {
                constexpr float kSelectedHoverRedBias = 0.65f;
                const glm::vec3 selected_hover_color =
                    active_group->color * (1.0f - kSelectedHoverRedBias) +
                    glm::vec3(1.0f, 0.02f, 0.02f) * kSelectedHoverRedBias;
                colors[lfs::rendering::kSelectionSelectedHoverColorIndex] =
                    glm::vec4(selected_hover_color, 1.0f);
            }
        }

    } // namespace

    lfs::rendering::ViewportRenderRequest buildViewportRenderRequest(
        const FrameContext& ctx,
        const glm::ivec2 render_size,
        const Viewport* const source_viewport,
        const std::optional<SplitViewPanelId> render_panel) {
        return buildViewportRenderRequest(
            ctx, render_size, source_viewport, render_panel, {0, 0}, {0, 0});
    }

    lfs::rendering::ViewportRenderRequest buildViewportRenderRequest(const FrameContext& ctx,
                                                                     const glm::ivec2 render_size,
                                                                     const Viewport* const source_viewport,
                                                                     const std::optional<SplitViewPanelId> render_panel,
                                                                     const glm::ivec2 subregion_origin,
                                                                     const glm::ivec2 subregion_full_size) {
        const Viewport& viewport = source_viewport ? *source_viewport : ctx.viewport;
        auto frame_view = ctx.makeFrameView(viewport, render_size);
        // A clipped target keeps the camera of the full image: its orthographic zoom
        // follows the full height, never the height of the tile.
        if (subregion_full_size.x > 0 && subregion_full_size.y > 0)
            frame_view.ortho_scale = ctx.rasterOrthoScale(viewport, subregion_full_size.y);
        frame_view = applySceneViewJitter(frame_view, ctx.scene_jitter_pixels);
        const bool selection_overlay_enabled = !ctx.training_active;
        const bool gaussian_selection_visible = selection_overlay_enabled && ctx.gaussian_selection_visible;
        const bool overlay_visible =
            selection_overlay_enabled && panelMatches(ctx.cursor_preview.panel, render_panel);
        const bool ring_selection_mode = ctx.cursor_preview.selection_mode == SelectionPreviewMode::Rings;
        const bool outline = selection_overlay_enabled && ctx.settings.selection_outline &&
                             !ctx.settings.point_cloud_mode && !ctx.settings.depth_view && !normalViewEnabled(ctx.settings) &&
                             std::any_of(ctx.scene_state.selected_node_mask.begin(), ctx.scene_state.selected_node_mask.end(),
                                         [](bool selected) { return selected; });

        lfs::rendering::ViewportRenderRequest request{
            .frame_view = frame_view,
            .deterministic_export = ctx.deterministic_export,
            .color_exposure = ctx.settings.color_exposure,
            .color_tonemapping = ctx.settings.color_tonemapping,
            .splat_render_profile = ctx.settings.splat_render_profile,
            .transparency_mode = ctx.settings.transparency_mode,
            .stochastic_max_frames = ctx.settings.stochastic_max_frames,
            .scaling_modifier = ctx.settings.scaling_modifier,
            .antialiasing = ctx.settings.antialiasing,
            .mip_filter = ctx.settings.mip_filter,
            .sh_degree = ctx.settings.sh_degree,
            .raster_backend = ctx.settings.raster_backend,
            .gut = ctx.settings.gut ||
                   lfs::rendering::isGutBackend(ctx.settings.raster_backend),
            .equirectangular = ctx.settings.equirectangular,
            .scene =
                {.model_transforms = &ctx.scene_state.model_transforms,
                 .transform_indices = ctx.scene_state.transform_indices,
                 .node_visibility_mask = ctx.scene_state.node_visibility_mask,
                 .node_active_sh_degrees = ctx.scene_state.node_active_sh_degrees},
            .filters = {},
            .reveal = ctx.scene_state.reveal,
            .custom_effect = ctx.scene_state.custom_effect,
            .overlay =
                {.markers =
                     {.show_object_outline = outline,
                      .outline_color = ctx.settings.selection_outline_color,
                      .outline_opacity = ctx.settings.selection_outline_opacity,
                      .outline_width = ctx.settings.selection_outline_width,
                      .outline_threshold = ctx.settings.selection_outline_threshold,
                      .outline_holes = ctx.settings.selection_outline_holes,

                      .show_rings = ctx.settings.show_rings || ring_selection_mode,
                      .ring_width = ctx.settings.ring_width,
                      .show_center_markers = ctx.settings.show_center_markers},
                 .cursor =
                     {.enabled = ctx.cursor_preview.active && ctx.cursor_preview.highlight_splats &&
                                 overlay_visible,
                      .cursor = {ctx.cursor_preview.x, ctx.cursor_preview.y},
                      .radius = ctx.cursor_preview.radius,
                      .saturation_preview = ctx.cursor_preview.saturation_mode,
                      .saturation_amount = ctx.cursor_preview.saturation_amount},
                 .emphasis =
                     {.mask = gaussian_selection_visible ? ctx.scene_state.selection_mask : nullptr,
                      .transient_mask =
                          {.mask = selection_overlay_enabled
                                       ? (ctx.cursor_preview.preview_selection ? ctx.cursor_preview.preview_selection
                                                                               : ctx.cursor_preview.selection_tensor)
                                       : nullptr,
                           .additive = selection_overlay_enabled && ctx.cursor_preview.add_mode},
                      .emphasized_node_mask = (selection_overlay_enabled &&
                                                       (ctx.settings.desaturate_unselected || outline)
                                                   ? ctx.scene_state.selected_node_mask
                                                   : std::vector<bool>{}),
                      .dim_non_emphasized = selection_overlay_enabled && ctx.settings.desaturate_unselected,
                      .focused_gaussian_id = (selection_overlay_enabled && ring_selection_mode && overlay_visible)
                                                 ? ctx.cursor_preview.focused_gaussian_id
                                                 : -1},
                 // Same FrameContext snapshot as emphasis.mask — no cross-frame lag.
                 .has_selection = gaussian_selection_visible && ctx.scene_state.has_selection},
            .transparent_background =
                environmentBackgroundUsesTransparentViewerCompositing(ctx.settings, ctx.has_learned_skybox),
            .depth_view = ctx.settings.depth_view &&
                          !(splitViewUsesGTComparison(ctx.settings.split_view_mode) &&
                            gtComparisonShowsLoss(ctx.settings.gt_comparison_mode)),
            .normal_view = normalViewEnabled(ctx.settings),
            .require_exact_depth = normalViewEnabled(ctx.settings) || ctx.exact_surface_picking || ctx.settings.show_camera_frustums ||
                                   std::any_of(ctx.scene_state.meshes.begin(), ctx.scene_state.meshes.end(),
                                               [](const auto& mesh) { return mesh.mesh != nullptr; }),
            .depth_view_min = ctx.settings.depth_view_min,
            .depth_view_max = ctx.settings.depth_view_max,
            .depth_visualization_mode = ctx.settings.depth_visualization_mode};

        if (selection_overlay_enabled ||
            request.overlay.markers.show_rings ||
            request.overlay.markers.show_center_markers) {
            populateSelectionColors(request.overlay.selection_colors, ctx);
        }

        applyGaussianCropBox(request.filters, ctx);
        applyGaussianEllipsoid(request.filters, ctx);
        applyGaussianCropPolygon(request.filters, ctx);
        applyDepthFilter(request.filters, ctx);
        request.frame_view.subregion_origin = subregion_origin;
        request.frame_view.subregion_full_size = subregion_full_size;
        // Align can sample anywhere, including away from camera overlays.
        if (!ctx.exact_surface_picking && ctx.settings.show_camera_frustums && !request.gut && !request.depth_view && !request.normal_view &&
            ctx.settings.split_view_mode == SplitViewMode::Disabled &&
            !render_panel && (!source_viewport || source_viewport == &ctx.viewport) &&
            std::none_of(ctx.scene_state.meshes.begin(), ctx.scene_state.meshes.end(),
                         [](const auto& mesh) { return mesh.mesh != nullptr; }) &&
            !trainingMovesCameras(ctx))
            request.exact_depth_sample_mask = frustumDepthSampleMask(ctx, request.frame_view);
        return request;
    }

    lfs::rendering::SplitViewPointCloudPanelRenderState buildSplitViewPointCloudPanelRenderState(
        const FrameContext& ctx, const glm::ivec2 render_size, const Viewport* const source_viewport) {
        const Viewport& viewport = source_viewport ? *source_viewport : ctx.viewport;
        const auto frame_view = ctx.makeFrameView(viewport, render_size);

        lfs::rendering::SplitViewPointCloudPanelRenderState state{
            .frame_view = frame_view,
            .render =
                {.scaling_modifier = ctx.settings.scaling_modifier,
                 .voxel_size = ctx.settings.voxel_size,
                 .equirectangular = ctx.settings.equirectangular},
            .scene =
                {.model_transforms = &ctx.scene_state.model_transforms,
                 .transform_indices = ctx.scene_state.transform_indices,
                 .node_visibility_mask = ctx.scene_state.node_visibility_mask},
            .filters = {},
            .overlay = {}};
        if (!ctx.training_active) {
            if (ctx.gaussian_selection_visible)
                state.overlay.selection_mask = ctx.scene_state.selection_mask;
            state.overlay.transient_mask.mask = ctx.cursor_preview.preview_selection
                                                    ? ctx.cursor_preview.preview_selection
                                                    : ctx.cursor_preview.selection_tensor;
            state.overlay.transient_mask.additive = ctx.cursor_preview.add_mode;
            populateSelectionColors(state.overlay.selection_colors, ctx);
        }
        applyPointCloudCropVolume(state.filters, ctx);
        applyDepthFilter(state.filters, ctx);
        return state;
    }

    static lfs::rendering::PointCloudRenderRequest buildPointCloudRenderRequestWithScene(
        const FrameContext& ctx, const glm::ivec2 render_size, const std::vector<glm::mat4>& model_transforms,
        const core::Scene* scene) {
        // Built for render_size, so an orthographic zoom follows that raster height.
        const auto frame_view = ctx.makeFrameView(ctx.viewport, render_size);

        lfs::rendering::PointCloudRenderRequest request{
            .frame_view = frame_view,
            .render =
                {.scaling_modifier = ctx.settings.scaling_modifier,
                 .voxel_size = ctx.settings.voxel_size,
                 .equirectangular = ctx.settings.equirectangular},
            .scene =
                {.model_transforms = &model_transforms,
                 .transform_indices = ctx.scene_state.transform_indices,
                 .node_visibility_mask = ctx.scene_state.node_visibility_mask},
            .filters = {},
            .overlay = {},
            .transparent_background =
                environmentBackgroundUsesTransparentViewerCompositing(ctx.settings, ctx.has_learned_skybox)};

        if (!ctx.training_active) {
            if (ctx.gaussian_selection_visible)
                request.overlay.selection_mask = ctx.scene_state.selection_mask;
            request.overlay.transient_mask.mask = ctx.cursor_preview.preview_selection
                                                      ? ctx.cursor_preview.preview_selection
                                                      : ctx.cursor_preview.selection_tensor;
            request.overlay.transient_mask.additive = ctx.cursor_preview.add_mode;
            populateSelectionColors(request.overlay.selection_colors, ctx);
        }

        applyPointCloudCropVolume(request.filters, ctx, scene);
        applyDepthFilter(request.filters, ctx);
        return request;
    }

    lfs::rendering::PointCloudRenderRequest buildPointCloudRenderRequest(
        const FrameContext& ctx, const glm::ivec2 render_size, const std::vector<glm::mat4>& model_transforms) {
        return buildPointCloudRenderRequestWithScene(ctx, render_size, model_transforms, nullptr);
    }

    std::vector<ViewportMeshDrawItem> buildViewportMeshDrawItems(
        const SceneRenderState& scene_state,
        const RenderSettings& settings,
        const glm::vec3& camera_backward) {
        const bool any_selected_mesh = std::any_of(
            scene_state.meshes.begin(),
            scene_state.meshes.end(),
            [](const auto& mesh) { return mesh.mesh && mesh.is_selected; });
        const bool any_selected_node = std::any_of(
            scene_state.selected_node_mask.begin(),
            scene_state.selected_node_mask.end(),
            [](const bool selected) { return selected; });
        const bool dim_non_emphasized =
            settings.desaturate_unselected && (any_selected_mesh || any_selected_node);

        const glm::vec3 headlight_dir = glm::length(camera_backward) > 1e-6f
                                            ? glm::normalize(camera_backward)
                                            : settings.mesh_light_dir;

        std::vector<ViewportMeshDrawItem> items;
        items.reserve(scene_state.meshes.size());
        for (const auto& mesh : scene_state.meshes) {
            if (!mesh.mesh && !mesh.collision) {
                continue;
            }
            ViewportMeshDrawItem item{};
            item.mesh = mesh.mesh;
            item.collision = mesh.collision;
            item.collision_opacity = settings.collision_preview_opacity;
            item.model = mesh.transform;
            item.light_dir = headlight_dir;
            item.camera_relative_light = true;
            item.light_intensity = settings.mesh_light_intensity;
            item.ambient = settings.mesh_ambient;
            item.backface_culling = settings.mesh_backface_culling;
            item.is_emphasized = mesh.is_selected;
            item.dim_non_emphasized = dim_non_emphasized;
            item.wireframe_overlay = settings.mesh_wireframe;
            item.wireframe_color = settings.mesh_wireframe_color;
            item.wireframe_width = settings.mesh_wireframe_width;
            item.shadow_enabled = settings.mesh_shadow_enabled;
            item.shadow_map_resolution = settings.mesh_shadow_resolution;
            items.push_back(item);
        }
        return items;
    }

    lfs::rendering::PointCloudRenderRequest buildPointCloudNodeRenderRequest(
        const FrameContext& ctx, const core::Scene& scene, const core::SceneNode& node,
        const glm::ivec2 render_size, const std::vector<glm::mat4>& transforms) {
        FrameContext scoped = ctx;
        scoped.scene_state.transform_indices.reset();
        scoped.scene_state.node_visibility_mask.clear();
        scoped.scene_state.selection_mask = scene.selectionMaskSliceForNode(node.id);
        scoped.scene_state.selected_cropbox_index = -1;
        std::erase_if(scoped.scene_state.cropboxes, [&](const auto& box) {
            return box.parent_splat_id != node.id;
        });
        std::erase_if(scoped.scene_state.ellipsoids, [&](const auto& ellipsoid) {
            return ellipsoid.parent_splat_id != node.id;
        });
        // Selection on the other comparison side must not suppress this node's
        // enabled crop filter, nor apply its brush-preview mask to this cloud.
        scoped.cursor_preview = {};
        scoped.scene_manager = nullptr;
        std::erase_if(scoped.scene_state.crop_polygons, [&](const auto& polygon) {
            return polygon.parent_splat_id != node.id;
        });
        const auto is_previewed_crop = [&](const core::NodeId id) {
            const auto* volume = scene.getNodeById(id);
            return volume && volume->parent_id == node.id && !isRoiVolume(scene, id);
        };
        scoped.gizmo.cropbox_active = ctx.gizmo.cropbox_active &&
                                      is_previewed_crop(previewedCropBox(ctx));
        scoped.gizmo.ellipsoid_active = ctx.gizmo.ellipsoid_active &&
                                        is_previewed_crop(previewedEllipsoid(ctx));
        scoped.gizmo.crop_polygon_active = ctx.gizmo.crop_polygon_active &&
                                           is_previewed_crop(previewedCropPolygon(ctx));
        // Selection is suppressed in scoped requests, but role resolution still needs the scene owner.
        auto request = buildPointCloudRenderRequestWithScene(scoped, render_size, transforms, &scene);
        // Preview tensors use the visible combined-model order. Keep only the
        // edited node's slice, with ownership through the render request.
        const auto* preview = ctx.cursor_preview.preview_selection
                                  ? ctx.cursor_preview.preview_selection
                                  : ctx.cursor_preview.selection_tensor;
        size_t offset = 0;
        if (!ctx.training_active && preview && preview->is_valid() && preview->ndim() == 1) {
            for (const auto& slot : scene.getVisibleSplatNodeSlots()) {
                if (!slot.node || !slot.node->model)
                    continue;
                const size_t count = slot.node->model->size();
                if (slot.node->id == node.id) {
                    const bool selected = slot.slot_index < ctx.scene_state.selected_node_mask.size() &&
                                          ctx.scene_state.selected_node_mask[slot.slot_index];
                    if (selected && offset + count <= preview->numel()) {
                        auto& transient = request.overlay.transient_mask;
                        transient.owned_mask = std::make_shared<core::Tensor>(preview->slice(0, offset, offset + count));
                        transient.mask = transient.owned_mask.get();
                        transient.additive = ctx.cursor_preview.add_mode;
                    }
                    break;
                }
                offset += count;
            }
        }
        return request;
    }

    bool isNodeComparable(const core::Scene& scene, const core::SceneNode& node) {
        switch (node.type) {
        case core::NodeType::SPLAT:
            if (hasRenderableGaussians(node.model.get())) {
                return true;
            }
            for (const auto& slot : scene.getCombinedSplatNodeSlots()) {
                if (slot.node && slot.node->id == node.id &&
                    slot.node->gaussian_count.load(std::memory_order_acquire) > 0) {
                    return true;
                }
            }
            return false;
        case core::NodeType::POINTCLOUD:
            return node.point_cloud && node.point_cloud->size() > 0;
        case core::NodeType::MESH:
            return node.mesh != nullptr && scene.isNodeEffectivelyVisible(node.id);
        default:
            return false;
        }
    }

    std::vector<NodeComparisonNode> nodeComparisonNodes(const core::Scene& scene) {
        std::vector<NodeComparisonNode> nodes;
        for (const auto& slot : scene.getVisibleSplatNodeSlots()) {
            nodes.push_back({.node = slot.node, .splat_slot = slot.slot_index});
        }
        for (const auto* node : scene.getNodes()) {
            if (node && node->type == core::NodeType::POINTCLOUD && node->point_cloud &&
                node->point_cloud->size() > 0 && scene.isNodeEffectivelyVisible(node->id)) {
                nodes.push_back({.node = node, .splat_slot = std::nullopt});
            }
        }
        for (const auto& mesh : scene.getVisibleMeshes()) {
            if (const auto* const node = scene.getNodeById(mesh.node_id)) {
                nodes.push_back({.node = node, .splat_slot = std::nullopt, .mesh = mesh.mesh});
            }
        }
        // Match the scene tree's depth-first order, independent of model type
        // and of the retained Gaussian render-slot order.
        std::unordered_map<core::NodeId, NodeComparisonNode> by_id;
        for (const auto& entry : nodes)
            by_id.emplace(entry.node->id, entry);
        nodes.clear();
        const auto visit = [&](auto&& self, const core::NodeId id) -> void {
            const auto* node = scene.getNodeById(id);
            if (!node)
                return;
            if (const auto it = by_id.find(id); it != by_id.end())
                nodes.push_back(it->second);
            for (const auto child : node->children)
                self(self, child);
        };
        for (const auto root : scene.getRootNodes())
            visit(visit, root);
        return nodes;
    }

    std::optional<NodeComparisonPair> resolveNodeComparisonPair(
        const core::Scene& scene,
        const size_t split_view_offset,
        const std::optional<core::NodeId> left_node_id,
        const std::optional<core::NodeId> right_node_id) {
        const auto visible_nodes = nodeComparisonNodes(scene);
        const auto auto_pair = nodeComparisonPairForOffset(visible_nodes.size(), split_view_offset);

        const auto resolve_pinned = [&](const std::optional<core::NodeId> id)
            -> std::optional<NodeComparisonNode> {
            if (!id || *id == core::NULL_NODE) {
                return std::nullopt;
            }
            for (const auto& entry : visible_nodes) {
                if (entry.node && entry.node->id == *id) {
                    return entry;
                }
            }
            const auto* const node = scene.getNodeById(*id);
            if (!node) {
                return std::nullopt;
            }
            // Explicitly pinned splats (owned or consolidated) and point clouds can
            // be compared even when hidden; meshes rely on the visible mesh pass.
            if (node->type == core::NodeType::SPLAT) {
                if (hasRenderableGaussians(node->model.get())) {
                    return NodeComparisonNode{.node = node, .splat_slot = std::nullopt};
                }
                for (const auto& slot : scene.getCombinedSplatNodeSlots()) {
                    if (slot.node && slot.node->id == node->id &&
                        slot.node->gaussian_count.load(std::memory_order_acquire) > 0) {
                        return NodeComparisonNode{.node = node, .splat_slot = slot.slot_index};
                    }
                }
                return std::nullopt;
            }
            if (node->type == core::NodeType::POINTCLOUD &&
                node->point_cloud && node->point_cloud->size() > 0) {
                return NodeComparisonNode{.node = node, .splat_slot = std::nullopt};
            }
            return std::nullopt;
        };

        const auto pinned_left = resolve_pinned(left_node_id);
        const auto pinned_right = resolve_pinned(right_node_id);

        if (pinned_left && pinned_right) {
            return NodeComparisonPair{.left = *pinned_left, .right = *pinned_right};
        }

        const auto pick_partner = [&](const core::NodeId exclude_id, const bool prefer_second)
            -> std::optional<NodeComparisonNode> {
            if (auto_pair) {
                const size_t first_choice = prefer_second ? auto_pair->second : auto_pair->first;
                const size_t second_choice = prefer_second ? auto_pair->first : auto_pair->second;
                if (visible_nodes[first_choice].node && visible_nodes[first_choice].node->id != exclude_id) {
                    return visible_nodes[first_choice];
                }
                if (visible_nodes[second_choice].node && visible_nodes[second_choice].node->id != exclude_id) {
                    return visible_nodes[second_choice];
                }
            }
            for (const auto& entry : visible_nodes) {
                if (entry.node && entry.node->id != exclude_id) {
                    return entry;
                }
            }
            return std::nullopt;
        };

        if (pinned_left) {
            if (const auto partner = pick_partner(pinned_left->node->id, true)) {
                return NodeComparisonPair{.left = *pinned_left, .right = *partner};
            }
            return std::nullopt;
        }
        if (pinned_right) {
            if (const auto partner = pick_partner(pinned_right->node->id, false)) {
                return NodeComparisonPair{.left = *partner, .right = *pinned_right};
            }
            return std::nullopt;
        }

        if (!auto_pair) {
            return std::nullopt;
        }
        return NodeComparisonPair{
            .left = visible_nodes[auto_pair->first],
            .right = visible_nodes[auto_pair->second]};
    }

    const core::SceneNode* nodeComparisonNodeForPanel(
        const core::Scene& scene,
        const size_t split_view_offset,
        const SplitViewPanelId panel,
        const std::optional<core::NodeId> left_node_id,
        const std::optional<core::NodeId> right_node_id) {
        const auto pair = resolveNodeComparisonPair(scene, split_view_offset, left_node_id, right_node_id);
        if (!pair) {
            return nullptr;
        }
        return panel == SplitViewPanelId::Right ? pair->right.node : pair->left.node;
    }

    void applyNodeComparisonNodeScope(
        lfs::rendering::GaussianSceneState& scene,
        lfs::rendering::GaussianFilterState& filters,
        lfs::rendering::GaussianOverlayState& overlay,
        const FrameContext& ctx,
        const core::SceneNode& node,
        const int visible_index) {
        // An owned model has one transform slot. Discard aggregate indices,
        // visibility and SH limits; the renderer uses this model's active SH
        // degree. The caller supplies the node's world transform separately.
        scene = {};
        if (visible_index >= 0) {
            const auto keep_matching = [visible_index](auto& regions, auto& primary) {
                using Filter = std::decay_t<decltype(regions[0])>;
                std::vector<Filter> kept;
                kept.reserve(regions.size());
                for (auto& region : regions) {
                    if (region.parent_node_index == visible_index) {
                        region.parent_node_index = 0;
                        kept.push_back(std::move(region));
                    }
                }
                regions = std::move(kept);
                if (!regions.empty()) {
                    primary = regions.front();
                } else {
                    primary.reset();
                }
            };
            keep_matching(filters.crop_regions, filters.crop_region);
            keep_matching(filters.ellipsoid_regions, filters.ellipsoid_region);

            std::vector<lfs::rendering::GaussianScopedCropPolygonFilter> kept_polygons;
            kept_polygons.reserve(filters.crop_polygon_regions.size());
            for (auto& region : filters.crop_polygon_regions) {
                if (region.parent_node_index == visible_index) {
                    region.parent_node_index = 0;
                    kept_polygons.push_back(std::move(region));
                }
            }
            filters.crop_polygon_regions = std::move(kept_polygons);
        } else {
            // Hidden pinned splats have no visible slot index; clear other nodes'
            // filters and rebuild only enabled volumes owned by this node.
            filters.crop_regions.clear();
            filters.crop_region.reset();
            filters.ellipsoid_regions.clear();
            filters.ellipsoid_region.reset();
            filters.crop_polygon_regions.clear();

            for (const auto& cb : ctx.scene_state.cropboxes) {
                if (!cb.data || !cb.data->enabled || cb.parent_splat_id != node.id ||
                    isTrainingRoiVolume(ctx, cb.node_id)) {
                    continue;
                }
                filters.crop_regions.push_back(lfs::rendering::GaussianScopedBoxFilter{
                    .bounds =
                        {.min = cb.data->min,
                         .max = cb.data->max,
                         .transform = glm::inverse(cb.world_transform)},
                    .inverse = cb.data->inverse,
                    .desaturate = ctx.settings.desaturate_cropping,
                    .parent_node_index = 0});
            }
            if (!filters.crop_regions.empty()) {
                filters.crop_region = filters.crop_regions.front();
            }
            for (const auto& el : ctx.scene_state.ellipsoids) {
                if (!el.data || !el.data->enabled || el.parent_splat_id != node.id) {
                    continue;
                }
                filters.ellipsoid_regions.push_back(lfs::rendering::GaussianScopedEllipsoidFilter{
                    .bounds =
                        {.radii = el.data->radii,
                         .transform = glm::inverse(el.world_transform)},
                    .inverse = el.data->inverse,
                    .desaturate = ctx.settings.desaturate_cropping,
                    .parent_node_index = 0});
            }
            if (!filters.ellipsoid_regions.empty()) {
                filters.ellipsoid_region = filters.ellipsoid_regions.front();
            }
            for (const auto& polygon : ctx.scene_state.crop_polygons) {
                if (!polygon.data || !polygon.data->enabled || polygon.parent_splat_id != node.id ||
                    isTrainingRoiVolume(ctx, polygon.node_id)) {
                    continue;
                }
                filters.crop_polygon_regions.push_back(lfs::rendering::GaussianScopedCropPolygonFilter{
                    .bounds =
                        {.vertices = polygon.data->vertices,
                         .half_depth = polygon.data->half_depth,
                         .transform = glm::inverse(polygon.world_transform)},
                    .inverse = polygon.data->inverse,
                    .desaturate = ctx.settings.desaturate_cropping,
                    .parent_node_index = 0});
            }
        }

        overlay.emphasis.mask.reset();
        overlay.has_selection = false;
        if (ctx.scene_manager && ctx.gaussian_selection_visible) {
            overlay.emphasis.mask =
                ctx.scene_manager->getScene().selectionMaskSliceForNode(node.id);
            overlay.has_selection =
                overlay.emphasis.mask && overlay.emphasis.mask->is_valid() &&
                overlay.emphasis.mask->numel() > 0 && ctx.scene_state.has_selection;
        }

        const bool selected =
            visible_index >= 0 &&
            static_cast<size_t>(visible_index) < ctx.scene_state.selected_node_mask.size() &&
            ctx.scene_state.selected_node_mask[static_cast<size_t>(visible_index)];
        overlay.emphasis.emphasized_node_mask =
            overlay.emphasis.dim_non_emphasized ? std::vector<bool>{selected} : std::vector<bool>{};
        size_t offset = 0;
        size_t count = 0;
        if (ctx.scene_manager) {
            for (const auto& slot : ctx.scene_manager->getScene().getVisibleSplatNodeSlots()) {
                if (!slot.node || !slot.node->model) {
                    continue;
                }
                const auto node_count = static_cast<size_t>(slot.node->model->size());
                if (slot.node->id == node.id) {
                    count = node_count;
                    break;
                }
                offset += node_count;
            }
        }
        auto& transient = overlay.emphasis.transient_mask;
        if (transient.mask && transient.mask->is_valid() &&
            transient.mask->ndim() == 1 && count > 0 &&
            offset + count <= transient.mask->numel()) {
            transient.owned_mask = std::make_shared<core::Tensor>(
                transient.mask->slice(0, offset, offset + count));
            transient.mask = transient.owned_mask.get();
        } else {
            transient = {};
        }
        const int focused = overlay.emphasis.focused_gaussian_id;
        overlay.emphasis.focused_gaussian_id =
            focused >= 0 && static_cast<size_t>(focused) >= offset &&
                    static_cast<size_t>(focused) < offset + count
                ? static_cast<int>(static_cast<size_t>(focused) - offset)
                : -1;
    }

    void scopeCustomEffectToSlot(std::optional<lfs::rendering::GaussianCustomEffectState>& effect,
                                 const int visible_index) {
        if (!effect)
            return;
        using State = lfs::rendering::GaussianCustomEffectState;
        const bool kept = visible_index >= 0 && static_cast<size_t>(visible_index) < effect->objects.size();
        effect->objects = {kept ? effect->objects[static_cast<size_t>(visible_index)] : State::Object{}};
        if (effect->global_binding == State::kNone && effect->reveal_binding == State::kNone &&
            effect->objects[0].binding == State::kNone)
            effect.reset();
    }

    NodeComparisonDepthSample resolveNodeComparisonDepthSample(
        const core::Scene& scene,
        const size_t split_view_offset,
        const SplitViewPanelId panel,
        const std::optional<core::NodeId> left_node_id,
        const std::optional<core::NodeId> right_node_id) {
        NodeComparisonDepthSample sample;
        const auto pair = resolveNodeComparisonPair(scene, split_view_offset, left_node_id, right_node_id);
        if (!pair) {
            return sample;
        }
        const auto& slot = panel == SplitViewPanelId::Right ? pair->right : pair->left;
        sample.node = slot.node;
        if (!slot.node || slot.node->type != core::NodeType::SPLAT) {
            return sample;
        }
        sample.visible_index = slot.splat_slot ? static_cast<int>(*slot.splat_slot) : -1;
        if (hasRenderableGaussians(slot.node->model.get())) {
            sample.model = slot.node->model.get();
            sample.uses_owned_node_model = true;
        } else if (slot.splat_slot) {
            sample.model = scene.peekCombinedModel();
        }
        return sample;
    }

    void scopeSceneRenderStateToVisibleSplatNode(
        SceneRenderState& state,
        const core::Scene& scene,
        const core::SceneNode& node,
        const int visible_index,
        const glm::mat4& visualizer_world_transform) {
        state.combined_model = node.model.get();
        state.model_transforms = {visualizer_world_transform};
        state.node_active_sh_degrees = node.model
                                           ? std::vector<int>{node.model->get_active_sh_degree()}
                                           : std::vector<int>{};
        state.transform_indices.reset();
        state.node_visibility_mask.clear();
        state.visible_splat_count = hasRenderableGaussians(node.model.get()) ? 1 : 0;
        scopeCustomEffectToSlot(state.custom_effect, visible_index);

        const auto keep_matching = [&node](auto& items) {
            using Item = std::decay_t<decltype(items[0])>;
            std::vector<Item> kept;
            kept.reserve(items.size());
            for (auto& item : items) {
                if (item.parent_splat_id == node.id) {
                    item.parent_node_index = 0;
                    kept.push_back(std::move(item));
                }
            }
            items = std::move(kept);
        };
        keep_matching(state.cropboxes);
        keep_matching(state.ellipsoids);
        keep_matching(state.crop_polygons);
        state.selected_cropbox_index = -1;
        for (size_t i = 0; i < state.cropboxes.size(); ++i) {
            if (state.cropboxes[i].data && state.cropboxes[i].data->enabled) {
                state.selected_cropbox_index = static_cast<int>(i);
                break;
            }
        }

        state.selection_mask = scene.selectionMaskSliceForNode(node.id);
        const bool selected =
            visible_index >= 0 &&
            static_cast<size_t>(visible_index) < state.selected_node_mask.size() &&
            state.selected_node_mask[static_cast<size_t>(visible_index)];
        state.selected_node_mask = {selected};
        state.has_selection = scene.hasSelection() && state.selection_mask &&
                              state.selection_mask->is_valid();
    }

    PointSceneRenderer::RenderRequest buildPointSceneRequest(const lfs::rendering::PointCloudRenderRequest& frame,
                                                             const RenderSettings& settings) {
        const auto& view = frame.frame_view;
        const glm::mat4 view_matrix = view.getViewMatrix();
        const auto intrinsics = view.getCameraIntrinsics();
        glm::mat4 projection = lfs::rendering::createProjectionMatrix(
            view.size, lfs::rendering::focalLengthToVFov(view.focal_length_mm), view.orthographic,
            view.ortho_scale, lfs::rendering::effectiveNearPlane(view.orthographic, view.near_plane), view.far_plane);
        if (!view.orthographic) {
            projection[0][0] = 2.0f * intrinsics.focal_x / view.size.x;
            projection[1][1] = 2.0f * intrinsics.focal_y / view.size.y;
            projection[2][0] = 1.0f - 2.0f * intrinsics.center_x / view.size.x;
            projection[2][1] = 2.0f * intrinsics.center_y / view.size.y - 1.0f;
        }
        // The projection is OpenGL NDC (Y up); images have a top-left origin.
        glm::mat4 clip_y_flip(1.0f);
        clip_y_flip[1][1] = -1.0f;
        PointSceneRenderer::RenderRequest request{};
        request.model_transforms = frame.scene.model_transforms;
        request.transform_indices = frame.scene.transform_indices.get();
        request.node_visibility_mask = &frame.scene.node_visibility_mask;
        request.selection_mask = frame.overlay.selection_mask.get();
        request.preview_selection_mask = frame.overlay.transient_mask.mask;
        request.selection_colors = &frame.overlay.selection_colors;
        request.preview_selection_additive = frame.overlay.transient_mask.additive;
        if (frame.filters.crop_box) {
            request.crop = PointSceneRenderer::CropBox{.to_local = frame.filters.crop_box->transform,
                                                       .min = frame.filters.crop_box->min,
                                                       .max = frame.filters.crop_box->max,
                                                       .inverse = frame.filters.crop_inverse,
                                                       .desaturate = frame.filters.crop_desaturate};
        } else if (frame.filters.crop_ellipsoid) {
            request.crop_ellipsoid = PointSceneRenderer::CropEllipsoid{.to_local = frame.filters.crop_ellipsoid->transform,
                                                                       .radii = frame.filters.crop_ellipsoid->radii,
                                                                       .inverse = frame.filters.crop_inverse,
                                                                       .desaturate = frame.filters.crop_desaturate};
        } else if (frame.filters.crop_polygon) {
            request.crop_polygon = PointSceneRenderer::CropPolygon{.to_local = frame.filters.crop_polygon->transform,
                                                                   .vertices = frame.filters.crop_polygon->vertices,
                                                                   .half_depth = frame.filters.crop_polygon->half_depth,
                                                                   .inverse = frame.filters.crop_inverse,
                                                                   .desaturate = frame.filters.crop_desaturate};
        }
        // The depth filter is a separate volume: it composes with whichever crop is set.
        const bool cull = frame.filters.cull_outside_view_volume;
        if (const auto& volume = frame.filters.view_volume; volume && (cull || frame.filters.dim_outside_view_volume))
            request.view_volume = PointSceneRenderer::ViewVolume{.window = frame.filters.screen_window,
                                                                 .to_local = volume->transform,
                                                                 .min = volume->min,
                                                                 .max = volume->max,
                                                                 .cull_outside = cull};
        request.view = view_matrix;
        request.view_projection = clip_y_flip * projection * view_matrix;
        request.size = view.size;
        request.pixel_geometry = {.storage_size = view.size,
                                  .full_raster_size = view.cameraSize(),
                                  .storage_origin = view.subregion_origin};
        request.background_color = view.background_color;
        request.transparent_background = frame.transparent_background;
        request.orthographic = view.orthographic;
        request.equirectangular = frame.render.equirectangular;
        request.ortho_scale = view.ortho_scale;
        request.focal_y = intrinsics.focal_y;
        request.voxel_size = frame.render.voxel_size;
        request.scaling_modifier = frame.render.scaling_modifier;
        request.depth_view = settings.depth_view;
        request.depth_view_min = settings.depth_view_min;
        request.depth_view_max = settings.depth_view_max;
        request.depth_visualization_mode = settings.depth_visualization_mode;
        return request;
    }

    ViewportMeshPassDesc buildViewportMeshes(const FrameContext& ctx, const RenderSettings& settings) {
        ViewportMeshPassDesc frame;
        const auto frame_view = ctx.makeFrameView();
        frame.view_projection = frame_view.getProjectionMatrix() * frame_view.getViewMatrix();
        frame.camera_position = frame_view.translation;
        frame.camera_backward = frame_view.rotation[2];
        frame.orthographic = frame_view.orthographic;
        frame.depth_view = settings.depth_view;
        frame.depth_view_min = settings.depth_view_min;
        frame.depth_view_max = settings.depth_view_max;
        frame.depth_grayscale = settings.depth_visualization_mode == lfs::rendering::DepthVisualizationMode::Grayscale;
        frame.items = buildViewportMeshDrawItems(ctx.scene_state, settings, frame.camera_backward);
        return frame;
    }

    void aimViewportEnvironment(ViewportEnvironment& environment, const lfs::rendering::FrameView& frame_view) {
        environment.camera_to_world = frame_view.rotation;
        environment.viewport_size = glm::vec2(frame_view.size);
        environment.orthographic = frame_view.orthographic;
        environment.ortho_shear = frame_view.ortho_shear;
        if (frame_view.intrinsics_override.has_value() && !frame_view.orthographic) {
            const auto& intr = *frame_view.intrinsics_override;
            environment.intrinsics = glm::vec4(intr.focal_x, intr.focal_y, intr.center_x, intr.center_y);
        } else {
            const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(frame_view.size, frame_view.focal_length_mm);
            environment.intrinsics = glm::vec4(fx, fy, frame_view.size.x * 0.5f, frame_view.size.y * 0.5f);
        }
    }

    ViewportEnvironment buildViewportEnvironment(const FrameContext& ctx, const RenderSettings& settings,
                                                 const bool enabled,
                                                 const std::shared_ptr<const std::filesystem::path>& environment_path,
                                                 const std::shared_ptr<const lfs::core::SkyboxSHSnapshot>& learned_skybox) {
        const bool use_skybox = learned_skybox && settings.environment_mode == EnvironmentBackgroundMode::Skysphere;
        ViewportEnvironment environment{
            .enabled = enabled,
            .map_path = use_skybox ? nullptr : environment_path,
            .skybox_sh = use_skybox ? learned_skybox : nullptr,
            .skybox_world_to_data = ctx.scene_state.skybox_world_to_data,
            .exposure = settings.environment_exposure,
            .rotation_radians = glm::radians(settings.environment_rotation_degrees),
            .equirectangular_view = settings.equirectangular,
        };
        aimViewportEnvironment(environment, ctx.makeFrameView());
        return environment;
    }

} // namespace lfs::vis
