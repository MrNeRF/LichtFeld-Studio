/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "align_ops.hpp"
#include "core/camera.hpp"
#include "core/exif.hpp"
#include "core/logger.hpp"
#include "core/services.hpp"
#include "gui/gui_manager.hpp"
#include "gui/string_keys.hpp"
#include "model_alignment_ops.hpp"
#include "model_snapshot.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "operator/operator_registry.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "training/training_manager.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer_impl.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <utility>

namespace lfs::vis::op {

    const OperatorDescriptor AlignPickPointOperator::DESCRIPTOR = {
        .builtin_id = BuiltinOp::AlignPickPoint,
        .python_class_id = {},
        .label = "Align to Ground",
        .description = "Pick 3 points to define ground plane",
        .icon = "align",
        .shortcut = "",
        .flags = OperatorFlags::REGISTER,
        .source = OperatorSource::CPP,
        .poll_deps = PollDependency::SCENE | PollDependency::SELECTION,
    };

    AlignPickPointOperator::AlignPickPointOperator()
        : PointPickOperator(services().alignPointPick(), 3, lichtfeld::Strings::Align::STATUS_NO_SURFACE) {}

    namespace {
        void collectSubtree(const core::Scene& scene, const core::NodeId id, std::vector<const core::SceneNode*>& nodes) {
            const auto* const node = scene.getNodeById(id);
            if (!node)
                return;
            nodes.push_back(node);
            for (const auto child : node->children)
                collectSubtree(scene, child, nodes);
        }

        bool hasPointCloud(const core::SceneNode& node) {
            return node.point_cloud && node.point_cloud->means.is_valid() && node.point_cloud->means.ndim() == 2 &&
                   node.point_cloud->means.shape()[1] == 3;
        }

        // Splats, points or photos.
        bool subtreeCanLevel(const core::Scene& scene, const core::NodeId id) {
            const auto* const node = scene.getNodeById(id);
            return node && (node->model || node->camera || hasPointCloud(*node) ||
                            std::ranges::any_of(node->children, [&](const auto child) { return subtreeCanLevel(scene, child); }));
        }

        // Points of the visible models and point clouds, in visualizer world space.
        std::vector<glm::vec3> levelPoints(const core::Scene& scene, const std::vector<const core::SceneNode*>& nodes) {
            constexpr std::size_t MAX_CLOUD_POINTS = 1'500'000;
            std::vector<glm::vec3> points;
            for (const auto* const node : nodes) {
                if (!scene.isNodeEffectivelyVisible(node->id))
                    continue;
                const glm::mat4 world = vis::scene_coords::nodeVisualizerWorldTransform(scene, node->id);
                const auto add = [&](const glm::vec3& point) { points.emplace_back(world * glm::vec4(point, 1.0f)); };
                if (node->model) {
                    for (const auto& center : snapshotCenters(*node->model, 0.3f))
                        add(center);
                } else if (hasPointCloud(*node)) {
                    const auto means = node->point_cloud->means.to(core::DataType::Float32).cpu().contiguous();
                    const auto count = static_cast<std::size_t>(means.shape()[0]);
                    const auto* const p = means.ptr<float>();
                    for (std::size_t i = 0; i < count; i += count / MAX_CLOUD_POINTS + 1)
                        add({p[3 * i], p[3 * i + 1], p[3 * i + 2]});
                }
            }
            return points;
        }

        // The photos these nodes were made from, in visualizer world space: those of the dataset around a
        // node, or else the ones below it. A group may hold other datasets that were turned another way.
        std::vector<geometry::LevelView> levelViews(const core::Scene& scene, const std::vector<core::NodeId>& targets) {
            constexpr std::size_t MAX_VIEWS = 200; // Each one opens its file.
            std::vector<core::NodeId> roots;
            for (const auto target : targets) {
                auto root = target;
                for (const auto* node = scene.getNodeById(target); node; node = scene.getNodeById(node->parent_id)) {
                    if (node->type == core::NodeType::DATASET) {
                        root = node->id;
                        break;
                    }
                    if (node->parent_id == core::NULL_NODE)
                        break;
                }
                if (std::ranges::find(roots, root) == roots.end())
                    roots.push_back(root);
            }
            std::vector<const core::SceneNode*> cameras;
            for (const auto root : roots)
                collectSubtree(scene, root, cameras);
            std::erase_if(cameras, [](const auto* node) {
                return node->type != core::NodeType::CAMERA || !node->camera || !node->camera->R().is_valid() || !node->camera->T().is_valid();
            });

            std::vector<const core::SceneNode*> sampled;
            std::vector<std::filesystem::path> files;
            for (std::size_t i = 0; i < cameras.size(); i += (cameras.size() + MAX_VIEWS - 1) / MAX_VIEWS) {
                sampled.push_back(cameras[i]);
                files.push_back(cameras[i]->camera->image_path());
            }
            const auto orientations = core::photo_orientations(files);

            std::vector<geometry::LevelView> views;
            for (std::size_t i = 0; i < sampled.size(); ++i) {
                const auto& camera = *sampled[i]->camera;
                const auto rotation = camera.R().cpu().contiguous();
                const auto translation = camera.T().cpu().contiguous();
                if (rotation.numel() != 9 || translation.numel() != 3)
                    continue;
                // Row-major world-to-camera, so glm reads it as camera-to-world.
                const glm::mat3 to_world = glm::make_mat3(rotation.ptr<float>());
                const glm::vec3 center = to_world * -glm::make_vec3(translation.ptr<float>());
                // The stored pixels follow the sensor; the tag tells which side of them is the bottom.
                const auto orientation = orientations[i];
                glm::vec3 down(0.0f, 1.0f, 0.0f);
                switch (orientation.value_or(1)) {
                case 3:
                case 4: down = {0.0f, -1.0f, 0.0f}; break;
                case 5:
                case 6: down = {1.0f, 0.0f, 0.0f}; break;
                case 7:
                case 8: down = {-1.0f, 0.0f, 0.0f}; break;
                default: break;
                }
                const glm::mat4 world = vis::scene_coords::nodeVisualizerWorldTransform(scene, sampled[i]->id);
                views.push_back({.center = glm::vec3(world * glm::vec4(center, 1.0f)),
                                 .right = glm::mat3(world) * (to_world * glm::vec3(down.y, -down.x, 0.0f)),
                                 .down = glm::mat3(world) * (to_world * down),
                                 .orientation_known = orientation.has_value()});
            }
            return views;
        }
    } // namespace

    OperatorResult AlignPickPointOperator::invoke(OperatorContext& ctx, OperatorProperties& props) {
        const auto result = PointPickOperator::invoke(ctx, props);
        if (props.get_or<bool>("auto_level", false)) {
            press_active_ = false; // No click started this.
            autoLevelOrNext(ctx);
            if (!auto_level_)
                return OperatorResult::CANCELLED;
        }
        return result;
    }

    void AlignPickPointOperator::pointsCleared() {
        if (!auto_level_)
            return;
        auto_level_.reset();
        services().alignPointPick().notifyChanged(); // There may have been no point to clear.
    }

    void AlignPickPointOperator::autoLevelOrNext(OperatorContext& ctx) {
        if (auto_level_ && services().getAlignPreviewEnabled()) {
            auto_level_->current = (auto_level_->current + 1) % auto_level_->choices.size();
            (void)updatePreview(ctx);
            return;
        }
        restorePreview(ctx);
        clearAllPoints();
        const auto& scene = ctx.scene().getScene();
        const auto targets = resolvePointPickTargets(ctx, true);
        if (targets.empty()) {
            setStatus(lichtfeld::Strings::Align::STATUS_NO_TARGET, 2.0);
            return;
        }
        AutoLevel level;
        try {
            std::vector<const core::SceneNode*> nodes;
            for (const auto id : targets) {
                level.targets.emplace_back(scene.getNodeById(id)->uuid, vis::scene_coords::nodeVisualizerWorldTransform(scene, id));
                collectSubtree(scene, id, nodes);
            }
            const auto points = [&] {
                auto* const trainers = services().trainerOrNull();
                const ModelReadGuard guard(trainers ? trainers->getTrainer() : nullptr);
                return levelPoints(scene, nodes);
            }();
            const auto views = levelViews(scene, targets);
            const auto patches = geometry::findFlatPatches(points);
            const auto estimate = geometry::estimateLevel(patches, views);
            if (!estimate) {
                setStatus("align.auto_level_failed", 5.0);
                return;
            }
            glm::dvec3 sum(0.0);
            std::size_t count = 0;
            for (const auto& point : points) {
                const glm::dvec3 p(point);
                if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
                    sum += p;
                    ++count;
                }
            }
            const glm::vec3 center = count ? glm::vec3(sum / static_cast<double>(count)) : glm::vec3(0.0f);
            level.confidence = estimate->confidence;
            for (const auto& down : estimate->down) {
                const auto floor = geometry::estimateFloorHeight(patches, views, down);
                level.choices.push_back({computeLevelTransform(down, center, floor), floor.has_value()});
            }
            const auto& best = estimate->down.front();
            LOG_INFO("Auto level: {} points, {} photos, down ({:.4f}, {:.4f}, {:.4f}), confidence {}, floor {}",
                     points.size(), views.size(), best.x, best.y, best.z, static_cast<int>(level.confidence),
                     level.choices.front().floor_found ? "found" : "not found");
        } catch (const std::exception& e) {
            LOG_ERROR("Auto level could not read the scene: {}", e.what());
            setStatus("align.auto_level_failed", 5.0);
            return;
        }
        auto_level_ = std::move(level);
        if (!updatePreview(ctx))
            auto_level_.reset();
        services().alignPointPick().notifyChanged();
        markOverlayDirty();
    }

    void AlignPickPointOperator::dropStaleAutoLevel(OperatorContext& ctx) {
        const auto& scene = ctx.scene().getScene();
        const auto targets = resolvePointPickTargets(ctx, true);
        const auto uuid = [&](const auto id) { return scene.getNodeById(id)->uuid; };
        const bool same = std::ranges::is_permutation(targets, auto_level_->targets, {}, uuid, &std::pair<core::Uuid, glm::mat4>::first);
        const bool moved = std::ranges::any_of(targets, [&](const auto id) {
            const auto then = std::ranges::find(auto_level_->targets, uuid(id), &std::pair<core::Uuid, glm::mat4>::first);
            return then != auto_level_->targets.end() && then->second != vis::scene_coords::nodeVisualizerWorldTransform(scene, id);
        });
        if (same && !moved)
            return;
        pointsCleared();
        if (moved)
            setStatus("align.auto_level_moved", 5.0);
        markOverlayDirty();
    }

    std::optional<OperatorResult> AlignPickPointOperator::prepareModal(OperatorContext& ctx) {
        if (auto_level_ && preview_targets_.empty())
            dropStaleAutoLevel(ctx);
        if (!preview_targets_.empty()) {
            const auto targets = resolvePointPickTargets(ctx, true);
            if (targets.size() != preview_targets_.size() ||
                std::any_of(preview_targets_.begin(), preview_targets_.end(), [&](const auto& saved) {
                    const auto* node = ctx.scene().getScene().getNodeById(saved.id);
                    return !node || node->uuid != saved.uuid ||
                           std::find(targets.begin(), targets.end(), saved.id) == targets.end();
                })) {
                restorePreview(ctx);
                clearAllPoints();
                (void)services().alignPointPick().takeUiAction();
                setStatus("align.status_targets_changed", 2.0);
                return OperatorResult::PASS_THROUGH;
            }
        }

        return std::nullopt;
    }

    bool AlignPickPointOperator::pointEditingBlocked() const {
        return services().getAlignPreviewEnabled();
    }

    void AlignPickPointOperator::beforePointEdit(OperatorContext& ctx) {
        restorePreview(ctx);
    }

    void AlignPickPointOperator::pointSampleApplied() {
        const auto facing = pickPanelFacing();
        services().setAlignCameraPosition(facing.camera_pos);
        pick_camera_backward_ = facing.camera_backward;
        pick_orthographic_ = facing.orthographic;
    }

    bool AlignPickPointOperator::applyPickedPoints(OperatorContext& ctx, float /*value*/) {
        return (auto_level_ || pointsAreNonDegenerate(picked_points_)) && applyAlignment(ctx);
    }

    void AlignPickPointOperator::handleToolUiAction(OperatorContext& ctx, const PointPickState::UiAction action) {
        if (action == PointPickState::UiAction::TogglePreview) {
            if (services().getAlignPreviewEnabled())
                restorePreview(ctx);
            else
                (void)updatePreview(ctx);
        } else if (action == PointPickState::UiAction::RefreshPreview && services().getAlignPreviewEnabled()) {
            (void)updatePreview(ctx);
        } else if (action == PointPickState::UiAction::AutoLevel) {
            autoLevelOrNext(ctx);
        }
    }

    OperatorResult AlignPickPointOperator::handleToolAction(OperatorContext& ctx, const input::Action action) {
        if (action != input::Action::APPLY_ALIGNMENT)
            return OperatorResult::PASS_THROUGH;
        if ((auto_level_ || picked_points_.size() == 3) && applyAlignment(ctx)) {
            clearAllPoints();
            return OperatorResult::FINISHED;
        }
        return OperatorResult::RUNNING_MODAL;
    }

    bool AlignPickPointOperator::poll(const OperatorContext& ctx,
                                      const OperatorProperties* /*props*/) const {
        return !resolvePointPickTargets(ctx, true).empty();
    }

    bool canAutoLevel(const OperatorContext& ctx) {
        return std::ranges::any_of(resolvePointPickTargets(ctx, true),
                                   [&](const auto id) { return subtreeCanLevel(ctx.scene().getScene(), id); });
    }

    AlignViewFacing AlignPickPointOperator::capturedFacing() const {
        return {services().getAlignCameraPosition(), pick_camera_backward_, pick_orthographic_};
    }

    AlignViewFacing AlignPickPointOperator::pickPanelFacing() const {
        auto* rm = services().renderingOrNull();
        auto* gm = services().guiOrNull();
        if (!rm || !gm || !gm->getViewer()) {
            return {};
        }

        const Viewport& primary = gm->getViewer()->getViewport();
        const auto panel_info = std::as_const(*rm).resolveViewerPanel(
            primary,
            gm->getViewportPos(),
            gm->getViewportSize(),
            std::nullopt,
            pick_panel_);
        const Viewport& viewport = panel_info && panel_info->valid() ? *panel_info->viewport : primary;
        return {viewport.camera.t,
                lfs::rendering::cameraBackward(viewport.camera.R),
                rm->getCameraProjectionSettings().orthographic};
    }

    void AlignPickPointOperator::restorePreview(OperatorContext& ctx) {
        auto& scene = ctx.scene().getScene();
        for (const auto& saved : preview_targets_) {
            if (auto* node = scene.getNodeById(saved.id); node && node->uuid == saved.uuid) {
                // Rollback must also restore a target that was locked during preview.
                node->local_transform.set(saved.local, false);
            }
        }
        scene.invalidateTransformCache();
        preview_targets_.clear();
        preview_snap_world_.reset();
        services().setAlignPreviewEnabled(false);
        syncPickedPointsToServices();
        if (auto* rm = services().renderingOrNull()) {
            rm->markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
        }
    }

    bool AlignPickPointOperator::updatePreview(OperatorContext& ctx) {
        if (!auto_level_ && !pointsAreNonDegenerate(picked_points_)) {
            return false;
        }
        auto& scene = ctx.scene().getScene();
        if (preview_targets_.empty()) {
            for (const auto id : resolvePointPickTargets(ctx, true)) {
                const auto* node = scene.getNodeById(id);
                preview_targets_.push_back({id, node->uuid, node->transform(),
                                            vis::scene_coords::nodeVisualizerWorldTransform(scene, id)});
            }
            if (preview_targets_.empty()) {
                setStatus(lichtfeld::Strings::Align::STATUS_NO_TARGET, 2.0);
                return false;
            }
            preview_snap_world_ = resolveAlignSnapTargetWorld(ctx.scene());
            preview_facing_ = capturedFacing();
        }
        std::optional<glm::mat4> transform;
        if (auto_level_) {
            transform = auto_level_->choices[auto_level_->current].transform;
        } else {
            AlignTransformInputs inputs{.p0 = picked_points_[0], .p1 = picked_points_[1], .p2 = picked_points_[2]};
            inputs.setFacing(preview_facing_);
            if (services().getAlignAxisSnapEnabled()) {
                inputs.snap_node_world = preview_snap_world_;
            }
            inputs.edge_to_world_x = services().getAlignEdgeToAxisEnabled();
            transform = computeAlignTransform(inputs);
        }
        if (!transform) {
            restorePreview(ctx);
            return false;
        }
        for (const auto& saved : preview_targets_) {
            const auto* node = scene.getNodeById(saved.id);
            if (!node || node->uuid != saved.uuid) {
                restorePreview(ctx);
                return false;
            }
            const auto local = vis::scene_coords::nodeLocalTransformFromVisualizerWorld(
                scene, saved.id, *transform * saved.world);
            if (!local) {
                restorePreview(ctx);
                return false;
            }
            ctx.scene().setNodeTransform(node->name, *local);
        }
        auto displayed_points = picked_points_;
        for (auto& point : displayed_points) {
            point = glm::vec3(*transform * glm::vec4(point, 1.0f));
        }
        services().alignPointPick().setPickedPoints(std::move(displayed_points));
        services().setAlignPreviewEnabled(true);
        press_active_ = false;
        press_point_index_.reset();
        drag_active_ = false;
        if (auto* rm = services().renderingOrNull()) {
            rm->markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
        }
        return true;
    }

    bool AlignPickPointOperator::applyAlignment(OperatorContext& ctx) {
        if (!services().getAlignPreviewEnabled() && !updatePreview(ctx)) {
            return false;
        }

        auto& scene = ctx.scene().getScene();
        std::vector<glm::mat4> originals;
        std::vector<std::string> names;
        for (const auto& saved : preview_targets_) {
            const auto* node = scene.getNodeById(saved.id);
            if (!node || node->uuid != saved.uuid || node->locked) {
                restorePreview(ctx);
                return false;
            }
            names.push_back(node->name);
            originals.push_back(saved.local);
        }
        auto entry = std::make_unique<SceneSnapshot>(ctx.scene(), "transform.align");
        if (!entry->captureTransformsBefore(names, originals)) {
            restorePreview(ctx);
            return false;
        }
        entry->captureAfter();
        pushSceneSnapshotIfChanged(std::move(entry));
        preview_targets_.clear();
        preview_snap_world_.reset();
        services().setAlignPreviewEnabled(false);
        return true;
    }

    void faceNormalTowardViewer(glm::vec3& normal, const glm::vec3& center, const AlignViewFacing& facing) {
        if (glm::dot(normal, facing.towardViewer(center)) < 0.0f) {
            normal = -normal;
        }
    }

    bool pointsAreNonDegenerate(const std::vector<glm::vec3>& points) {
        if (points.size() != 3) {
            return false;
        }
        const glm::vec3 cross_v = glm::cross(points[1] - points[0], points[2] - points[0]);
        const float cross_len = glm::length(cross_v);
        return std::isfinite(cross_len) && cross_len > 1e-6f;
    }

    bool snapAlignNormalToNodeAxes(glm::vec3& normal,
                                   const glm::mat4& node_world,
                                   const float max_degrees) {
        const float max_rad = glm::radians(max_degrees);
        const float min_cos = std::cos(max_rad);

        glm::vec3 best_axis(0.0f);
        float best_abs_dot = -1.0f;
        int best_sign = 1;

        for (int axis = 0; axis < 3; ++axis) {
            glm::vec3 col(node_world[axis]);
            const float len = glm::length(col);
            if (len <= 1e-6f) {
                continue;
            }
            col /= len;
            const float d = glm::dot(normal, col);
            const float abs_d = std::abs(d);
            if (abs_d > best_abs_dot) {
                best_abs_dot = abs_d;
                best_axis = col;
                best_sign = d >= 0.0f ? 1 : -1;
            }
        }

        if (best_abs_dot < min_cos || best_abs_dot < 0.0f) {
            return false;
        }

        normal = best_axis * static_cast<float>(best_sign);
        return true;
    }

    namespace {
        bool isFinite(const glm::vec3& v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

        std::optional<glm::vec3> unitDirection(const glm::vec3& direction) {
            const float length = glm::length(direction);
            if (!isFinite(direction) || !std::isfinite(length) || !(length > 0.0f))
                return std::nullopt;
            return direction / length;
        }
    } // namespace

    glm::mat4 rotationToWorldUp(const glm::vec3& direction) {
        const auto unit = unitDirection(direction);
        if (!unit)
            return glm::mat4(1.0f);
        const glm::vec3 up = *unit;
        constexpr glm::vec3 kTargetUp(0.0f, 1.0f, 0.0f);
        const float up_dot = glm::dot(up, kTargetUp);
        const glm::vec3 axis = glm::cross(up, kTargetUp);
        const float axis_len = glm::length(axis);
        if (axis_len > 1e-6f) {
            return glm::rotate(glm::mat4(1.0f), std::atan2(axis_len, up_dot), axis / axis_len);
        }
        return up_dot < 0.0f ? glm::rotate(glm::mat4(1.0f), glm::pi<float>(), glm::vec3(1.0f, 0.0f, 0.0f)) : glm::mat4(1.0f);
    }

    glm::mat4 computeLevelTransform(const glm::vec3& down, const glm::vec3& center, const std::optional<float> floor_height) {
        const auto unit = unitDirection(down);
        if (!unit || !isFinite(center) || (floor_height && !std::isfinite(*floor_height)))
            return glm::mat4(1.0f);
        const glm::vec3 up = -*unit;
        glm::vec3 leveled_center = center;
        if (floor_height) {
            leveled_center.y = glm::dot(center, up) - *floor_height;
        }
        return glm::translate(glm::mat4(1.0f), leveled_center) * rotationToWorldUp(up) * glm::translate(glm::mat4(1.0f), -center);
    }

    std::optional<glm::mat4> computeAlignTransform(const AlignTransformInputs& in) {
        const glm::vec3 v01 = in.p1 - in.p0;
        const glm::vec3 v02 = in.p2 - in.p0;
        const glm::vec3 cross_v = glm::cross(v01, v02);
        const float cross_len = glm::length(cross_v);
        if (!std::isfinite(cross_len) || cross_len <= 1e-6f) {
            return std::nullopt;
        }

        glm::vec3 normal = cross_v / cross_len;
        const glm::vec3 center = (in.p0 + in.p1 + in.p2) / 3.0f;
        faceNormalTowardViewer(normal, center, in.facing());

        if (in.snap_node_world) {
            (void)snapAlignNormalToNodeAxes(normal, *in.snap_node_world);
        }

        glm::mat4 rotation = rotationToWorldUp(normal);
        if (in.edge_to_world_x) {
            rotation = alignEdgeToWorldXRotation(rotation, in.p0, in.p1) * rotation;
        }

        const glm::mat4 to_origin = glm::translate(glm::mat4(1.0f), -center);
        const glm::mat4 from_origin =
            glm::translate(glm::mat4(1.0f), glm::vec3(center.x, 0.0f, center.z));
        return from_origin * rotation * to_origin;
    }

    std::optional<glm::mat4> resolveAlignSnapTargetWorld(const SceneManager& scene_manager) {
        const auto& scene = scene_manager.getScene();
        for (const auto& name : scene_manager.getSelectedNodeNames()) {
            const auto* const node = scene.getNode(name);
            if (!node) {
                continue;
            }
            const core::NodeId target_id = resolvePointPickTargetId(scene, *node, true);
            if (target_id == core::NULL_NODE) {
                continue;
            }
            return vis::scene_coords::nodeVisualizerWorldTransform(scene, target_id);
        }
        return std::nullopt;
    }

    glm::mat4 alignEdgeToWorldXRotation(const glm::mat4& up_rotation,
                                        const glm::vec3& p0,
                                        const glm::vec3& p1) {
        const glm::vec3 rotated_edge = glm::mat3(up_rotation) * (p1 - p0);
        const glm::vec2 xz(rotated_edge.x, rotated_edge.z);
        const float len = glm::length(xz);
        if (len <= 1e-6f) {
            return glm::mat4(1.0f);
        }
        // glm::rotate around +Y: x' = x cos θ + z sin θ, z' = -x sin θ + z cos θ.
        // θ = atan2(z, x) maps (x, z) onto (+len, 0).
        const float yaw = std::atan2(xz.y, xz.x);
        return glm::rotate(glm::mat4(1.0f), yaw, glm::vec3(0.0f, 1.0f, 0.0f));
    }

    void registerAlignOperators() {
        operators().registerOperator(BuiltinOp::ModelAlignment, ModelAlignmentOperator::DESCRIPTOR,
                                     [] { return std::make_unique<ModelAlignmentOperator>(); });
        operators().registerOperator(BuiltinOp::AlignPickPoint, AlignPickPointOperator::DESCRIPTOR,
                                     [] { return std::make_unique<AlignPickPointOperator>(); });
    }

    void unregisterAlignOperators() {
        operators().unregisterOperator(BuiltinOp::ModelAlignment);
        operators().unregisterOperator(BuiltinOp::AlignPickPoint);
    }

} // namespace lfs::vis::op
