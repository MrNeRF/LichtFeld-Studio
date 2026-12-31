/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GLM_ENABLE_EXPERIMENTAL

#include "visualizer/gui_capabilities.hpp"

#include "core/crop_polygon.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/editor_context.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/mesh_data.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/splat_data_transform.hpp"
#include "lfs/training/live_model_mutation_guard.hpp"
#include "lfs/training/sh_value_storage.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "training/training_manager.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include <algorithm>
#include <cmath>
#include <format>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <unordered_set>

namespace lfs::vis::cap {

    bool isTransformableNodeType(const core::NodeType type) {
        return type == core::NodeType::DATASET ||
               type == core::NodeType::GROUP ||
               type == core::NodeType::PLY_SEQUENCE ||
               type == core::NodeType::SPLAT ||
               type == core::NodeType::POINTCLOUD ||
               type == core::NodeType::CROPBOX ||
               type == core::NodeType::ELLIPSOID ||
               type == core::NodeType::CROP_POLYGON ||
               type == core::NodeType::MESH ||
               type == core::NodeType::COLLISION;
    }

    bool isAlignTransformTargetType(const core::NodeType type) {
        switch (type) {
        case core::NodeType::SPLAT:
        case core::NodeType::POINTCLOUD:
        case core::NodeType::GROUP:
        case core::NodeType::PLY_SEQUENCE:
        case core::NodeType::DATASET:
        case core::NodeType::MESH:
            return true;
        default:
            return false;
        }
    }

    namespace {

        struct TransformTargetSelection {
            std::vector<std::string> requested_names;
            std::vector<std::string> editable_names;
            bool found_locked = false;
            bool found_untransformable = false;
        };

        constexpr float kTransformEpsilon = 1e-6f;
        constexpr float kCropVolumeMinExtent = 1e-4f;

        enum class CropVolumeShape {
            Box,
            Ellipsoid,
        };

        [[nodiscard]] bool is_identity_transform(const glm::mat4& transform) {
            const glm::mat4 identity(1.0f);
            for (int col = 0; col < 4; ++col) {
                for (int row = 0; row < 4; ++row) {
                    if (std::abs(transform[col][row] - identity[col][row]) > kTransformEpsilon)
                        return false;
                }
            }
            return true;
        }

        bool normalize_rotation_basis(glm::vec3& col0,
                                      glm::vec3& col1,
                                      glm::vec3& col2,
                                      glm::vec3& scale);

        [[nodiscard]] bool has_significant_rotation(const glm::mat4& transform) {
            glm::mat3 rotation(transform);
            for (int column = 0; column < 3; ++column) {
                const float scale = glm::length(rotation[column]);
                if (scale <= 1e-8f)
                    return false; // Native SH skips a degenerate basis.
                rotation[column] /= scale;
            }
            // SH directions retain shear and reflection. The decomposition
            // helper removes reflection signs and cannot decide this branch.
            for (int column = 0; column < 3; ++column)
                for (int row = 0; row < 3; ++row)
                    if (std::abs(rotation[column][row] - (column == row ? 1.0f : 0.0f)) > kTransformEpsilon)
                        return true;
            return false;
        }

        [[nodiscard]] std::string crop_volume_shape_label(const CropVolumeShape shape) {
            return shape == CropVolumeShape::Box ? "Crop Box" : "Ellipsoid";
        }

        [[nodiscard]] std::string crop_volume_conversion_label(const CropVolumeShape shape) {
            return "Convert to " + crop_volume_shape_label(shape);
        }

        [[nodiscard]] vis::op::SceneGraphCaptureOptions crop_volume_history_options() {
            return vis::op::SceneGraphCaptureOptions{
                .mode = vis::op::SceneGraphCaptureMode::FULL,
                .include_selected_nodes = true,
                .include_scene_context = false,
            };
        }

        void sync_crop_volume_render_settings(RenderingManager* rendering_manager,
                                              const core::SceneNode& node,
                                              const CropVolumeShape shape) {
            if (!rendering_manager)
                return;

            auto settings = rendering_manager->getSettings();
            if (shape == CropVolumeShape::Box) {
                settings.show_crop_box = node.visible.get();
                settings.use_crop_box = node.cropbox ? node.cropbox->enabled : false;
                settings.show_ellipsoid = false;
                settings.use_ellipsoid = false;
            } else {
                settings.show_ellipsoid = node.visible.get();
                settings.use_ellipsoid = node.ellipsoid ? node.ellipsoid->enabled : false;
                settings.show_crop_box = false;
                settings.use_crop_box = false;
            }
            rendering_manager->updateSettings(settings, DirtyFlag::SPLATS | DirtyFlag::OVERLAY);
        }

        std::expected<core::NodeId, std::string> convert_crop_volume_in_place(
            SceneManager& scene_manager,
            RenderingManager* rendering_manager,
            const core::NodeId node_id,
            const CropVolumeShape target_shape) {
            auto& scene = scene_manager.getScene();
            auto* node = scene.getNodeById(node_id);
            if (!node)
                return std::unexpected("Crop volume node not found");

            if (target_shape == CropVolumeShape::Box && node->type == core::NodeType::CROPBOX && node->cropbox) {
                sync_crop_volume_render_settings(rendering_manager, *node, target_shape);
                return node_id;
            }
            if (target_shape == CropVolumeShape::Ellipsoid && node->type == core::NodeType::ELLIPSOID && node->ellipsoid) {
                sync_crop_volume_render_settings(rendering_manager, *node, target_shape);
                return node_id;
            }

            if (target_shape == CropVolumeShape::Box && (!node->ellipsoid || node->type != core::NodeType::ELLIPSOID))
                return std::unexpected("Invalid ellipsoid target");
            if (target_shape == CropVolumeShape::Ellipsoid && (!node->cropbox || node->type != core::NodeType::CROPBOX))
                return std::unexpected("Invalid crop box target");

            const auto node_name = node->name;
            const auto history_options = crop_volume_history_options();
            auto history_before = vis::op::SceneGraphPatchEntry::captureState(scene_manager, {node_name}, history_options);

            if (target_shape == CropVolumeShape::Box) {
                const auto source = *node->ellipsoid;
                auto data = std::make_unique<core::CropBoxData>();
                const glm::vec3 radii = glm::max(source.radii, glm::vec3(kCropVolumeMinExtent));
                data->min = -radii;
                data->max = radii;
                data->inverse = source.inverse;
                data->enabled = source.enabled;
                data->color = source.color;
                data->line_width = source.line_width;
                data->flash_intensity = source.flash_intensity;
                data->role = source.role;
                node->type = core::NodeType::CROPBOX;
                node->ellipsoid.reset();
                node->cropbox = std::move(data);
            } else {
                const auto source = *node->cropbox;
                auto data = std::make_unique<core::EllipsoidData>();
                const glm::vec3 local_center = (source.min + source.max) * 0.5f;
                const glm::vec3 half_extents = glm::max((source.max - source.min) * 0.5f, glm::vec3(kCropVolumeMinExtent));
                if (glm::length(local_center) > kCropVolumeMinExtent) {
                    scene.setNodeTransform(node_name, scene.getNodeTransform(node_name) * glm::translate(glm::mat4(1.0f), local_center));
                    node = scene.getNodeById(node_id);
                    if (!node)
                        return std::unexpected("Crop volume node not found after normalization");
                }
                data->radii = half_extents;
                data->inverse = source.inverse;
                data->enabled = source.enabled;
                data->color = source.color;
                data->line_width = source.line_width;
                data->flash_intensity = source.flash_intensity;
                data->role = source.role;
                node->type = core::NodeType::ELLIPSOID;
                node->cropbox.reset();
                node->ellipsoid = std::move(data);
            }

            // The volume is replaced by one of the other shape; no Gaussian changes.
            scene.notifyMutation(core::Scene::MutationType::NODE_ADDED);
            if (rendering_manager)
                rendering_manager->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
            sync_crop_volume_render_settings(rendering_manager, *node, target_shape);

            vis::op::undoHistory().push(std::make_unique<vis::op::SceneGraphPatchEntry>(
                scene_manager,
                crop_volume_conversion_label(target_shape),
                std::move(history_before),
                vis::op::SceneGraphPatchEntry::captureState(scene_manager, {node_name}, history_options)));

            return node_id;
        }

        void remove_opposite_crop_volume_if_present(SceneManager& scene_manager,
                                                    RenderingManager* rendering_manager,
                                                    const core::NodeId keep_id,
                                                    const core::NodeId remove_id,
                                                    const CropVolumeShape keep_shape) {
            if (remove_id == core::NULL_NODE || remove_id == keep_id)
                return;

            auto& scene = scene_manager.getScene();
            const auto* const keep_node = scene.getNodeById(keep_id);
            const auto* const remove_node = scene.getNodeById(remove_id);
            if (!keep_node || !remove_node)
                return;

            const auto keep_name = keep_node->name;
            const auto remove_name = remove_node->name;
            const auto history_options = crop_volume_history_options();
            auto history_before =
                vis::op::SceneGraphPatchEntry::captureState(scene_manager, {keep_name, remove_name}, history_options);

            scene.removeNode(remove_name, false);
            if (rendering_manager)
                rendering_manager->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);

            if (const auto* const updated_keep = scene.getNodeById(keep_id))
                sync_crop_volume_render_settings(rendering_manager, *updated_keep, keep_shape);

            vis::op::undoHistory().push(std::make_unique<vis::op::SceneGraphPatchEntry>(
                scene_manager,
                "Remove Duplicate Crop Volume",
                std::move(history_before),
                vis::op::SceneGraphPatchEntry::captureState(scene_manager, {keep_name}, history_options)));
        }

        // One crop volume per splat and role: a new box or ellipsoid replaces a drawn polygon
        // of the same role inside the same history entry, and a new polygon replaces either shape.
        [[nodiscard]] std::vector<std::string> replace_crop_polygon_names(const core::Scene& scene,
                                                                          const core::NodeId parent_id,
                                                                          const core::CropRole role) {
            const auto* const polygon =
                scene.getNodeById(scene.getCropForRole(parent_id, role, core::NodeType::CROP_POLYGON));
            return polygon ? std::vector<std::string>{polygon->name} : std::vector<std::string>{};
        }

        // The dataset point cloud's volumes are named by role (its ROI and its Crop), others by shape.
        [[nodiscard]] bool names_crop_volumes_by_role(const core::Scene& scene, const core::SceneNode& parent,
                                                      const core::CropRole role) {
            return isPreTrainingPointCloud(scene, parent) || role == core::CropRole::Secondary;
        }

        [[nodiscard]] std::string crop_volume_name(const core::Scene& scene, const core::SceneNode& parent,
                                                   const core::CropRole role, const std::string_view shape_suffix) {
            if (names_crop_volumes_by_role(scene, parent, role))
                return parent.name + (role == core::CropRole::Primary ? "_ROI" : "_Crop");
            return parent.name + std::string(shape_suffix);
        }

        // A volume named by role, and the ROI bound to the training model, stays one node across shape changes,
        // so its UUID, its selection and the project's reference to it survive.
        [[nodiscard]] bool keeps_node_across_shapes(const core::Scene& scene, const core::SceneNode& volume) {
            const auto* const owner = scene.getNodeById(volume.parent_id);
            const auto role = volume.cropRole();
            return owner && role && (names_crop_volumes_by_role(scene, *owner, *role) || isTrainingRoi(scene, volume));
        }

        // The box around a polygon prism; writers keep the outline centred on the volume's origin.
        [[nodiscard]] glm::vec3 crop_polygon_half_extents(const core::CropPolygonData& polygon) {
            return glm::max(glm::vec3(core::crop_polygon::outlineHalfExtents(polygon.vertices), polygon.half_depth),
                            glm::vec3(kCropVolumeMinExtent));
        }

        template <typename Data>
        void copy_crop_volume_style(const core::CropPolygonData& source, Data& target) {
            target.inverse = source.inverse;
            target.enabled = source.enabled;
            target.color = source.color;
            target.line_width = source.line_width;
            target.flash_intensity = source.flash_intensity;
            target.role = source.role;
        }

        [[nodiscard]] lfs::Error crop_polygon_error(const lfs::ErrorCode code, std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .severity = lfs::Severity::Error,
                .retryability = lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message = message,
                .detail = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = {},
                .native = std::nullopt,
            });
        }

        // A point cloud holds its ROI and its Crop side by side. Replacing one role's volume records the
        // owner's children, so undo puts the volume back in its old place and the sibling's history stays valid.
        [[nodiscard]] vis::op::SceneGraphStateSnapshot capture_crop_volume_owner(const SceneManager& scene_manager,
                                                                                 const core::NodeId owner_id,
                                                                                 const std::vector<std::string>& volume_names) {
            const auto& scene = scene_manager.getScene();
            std::vector<core::Uuid> volume_uuids;
            for (const auto& name : volume_names)
                if (const auto* const node = scene.getNode(name))
                    volume_uuids.push_back(node->uuid);
            return vis::op::SceneGraphPatchEntry::captureStateByIds(
                scene_manager, {owner_id},
                vis::op::SceneGraphCaptureOptions{
                    .mode = vis::op::SceneGraphCaptureMode::FULL,
                    .include_selected_nodes = false,
                    .include_scene_context = false,
                    .preserve_node_ids = false,
                    .scoped_topology = true,
                    .payload_uuids = std::move(volume_uuids),
                });
        }

        // Gives the volume node another shape in one undo step; exactly one of the shape data is set.
        core::NodeId reshape_crop_volume(SceneManager& scene_manager,
                                         RenderingManager* rendering_manager,
                                         const core::NodeId volume_id,
                                         std::unique_ptr<core::CropBoxData> cropbox,
                                         std::unique_ptr<core::EllipsoidData> ellipsoid,
                                         std::unique_ptr<core::CropPolygonData> polygon,
                                         const glm::mat4& local_transform,
                                         const std::string& label) {
            auto& scene = scene_manager.getScene();
            auto* const node = scene.getNodeById(volume_id);
            if (!node)
                return core::NULL_NODE;
            const std::string name = node->name;
            const core::NodeId owner_id = node->parent_id;
            auto history_before = capture_crop_volume_owner(scene_manager, owner_id, {name});
            node->type = cropbox     ? core::NodeType::CROPBOX
                         : ellipsoid ? core::NodeType::ELLIPSOID
                                     : core::NodeType::CROP_POLYGON;
            node->cropbox = std::move(cropbox);
            node->ellipsoid = std::move(ellipsoid);
            node->crop_polygon = std::move(polygon);
            scene.setNodeTransform(name, local_transform);
            scene.notifyMutation(core::Scene::MutationType::NODE_ADDED);
            if (rendering_manager)
                rendering_manager->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
            vis::op::undoHistory().push(std::make_unique<vis::op::SceneGraphPatchEntry>(
                scene_manager, label, std::move(history_before),
                capture_crop_volume_owner(scene_manager, owner_id, {name})));
            return volume_id;
        }

        // A role-named polygon becomes a box or an ellipsoid of its footprint, keeping its node.
        core::NodeId reshape_crop_polygon(SceneManager& scene_manager,
                                          RenderingManager* rendering_manager,
                                          const core::SceneNode& polygon_node,
                                          const CropVolumeShape target_shape) {
            const auto& polygon = *polygon_node.crop_polygon;
            const glm::vec3 half_extents = crop_polygon_half_extents(polygon);
            std::unique_ptr<core::CropBoxData> cropbox;
            std::unique_ptr<core::EllipsoidData> ellipsoid;
            if (target_shape == CropVolumeShape::Box) {
                cropbox = std::make_unique<core::CropBoxData>();
                cropbox->min = -half_extents;
                cropbox->max = half_extents;
                copy_crop_volume_style(polygon, *cropbox);
            } else {
                ellipsoid = std::make_unique<core::EllipsoidData>();
                ellipsoid->radii = half_extents;
                copy_crop_volume_style(polygon, *ellipsoid);
            }
            const core::NodeId id = reshape_crop_volume(
                scene_manager, rendering_manager, polygon_node.id, std::move(cropbox), std::move(ellipsoid), nullptr,
                polygon_node.local_transform.get(), crop_volume_conversion_label(target_shape));
            if (const auto* const node = scene_manager.getScene().getNodeById(id))
                sync_crop_volume_render_settings(rendering_manager, *node, target_shape);
            return id;
        }

        void remove_crop_volumes(core::Scene& scene,
                                 RenderingManager* rendering_manager,
                                 const std::vector<std::string>& names) {
            for (const auto& name : names)
                scene.removeNode(name, false);
            if (!names.empty() && rendering_manager)
                rendering_manager->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
        }

        [[nodiscard]] lfs::Result<void> crop_polygon_failure(const lfs::ErrorCode code, std::string message) {
            return lfs::Result<void>::failure(crop_polygon_error(code, std::move(message)));
        }

        [[nodiscard]] const core::SceneNode* find_crop_polygon(const core::Scene& scene, const core::NodeId polygon_id) {
            const auto* const node = scene.getNodeById(polygon_id);
            return node && node->type == core::NodeType::CROP_POLYGON && node->crop_polygon ? node : nullptr;
        }

        // The polygon node's transform without its scale: the frame its outline was drawn in.
        [[nodiscard]] std::optional<glm::mat4> unscaled_crop_polygon_frame(const glm::mat4& transform) {
            glm::mat4 frame = transform;
            for (int axis = 0; axis < 3; ++axis) {
                const float length = glm::length(glm::vec3(frame[axis]));
                if (!std::isfinite(length) || !(length > 0.0f))
                    return std::nullopt;
                frame[axis] /= length;
            }
            return frame;
        }

        // A crop polygon edit as one history entry: its data and node transform change together.
        [[nodiscard]] lfs::Result<void> commit_crop_polygon_edit(SceneManager& scene_manager,
                                                                 RenderingManager* rendering_manager,
                                                                 const core::SceneNode& node,
                                                                 const core::CropPolygonData& data,
                                                                 const glm::mat4& transform) {
            for (int column = 0; column < 4; ++column) {
                for (int row = 0; row < 4; ++row) {
                    if (!std::isfinite(transform[column][row]))
                        return crop_polygon_failure(lfs::ErrorCode::InvalidArgument,
                                                    "The crop polygon transform is not finite");
                }
            }

            auto& scene = scene_manager.getScene();
            const std::string name = node.name;
            const auto before_data = *node.crop_polygon;
            const glm::mat4 before_transform = scene_manager.getNodeTransform(name);
            const bool show_before = node.visible;
            if (!scene.setCropPolygonData(node.id, data))
                return crop_polygon_failure(lfs::ErrorCode::InvalidArgument,
                                            "The crop polygon outline or depth is degenerate");
            scene_manager.setNodeTransform(name, transform);
            scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);
            if (rendering_manager)
                rendering_manager->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);

            auto entry = std::make_unique<vis::op::CropPolygonUndoEntry>(
                scene_manager, name, before_data, before_transform, show_before);
            if (entry->hasChanges())
                vis::op::undoHistory().push(std::move(entry));
            return {};
        }

        [[nodiscard]] bool is_float_nx3(const core::Tensor& tensor) {
            return tensor.is_valid() &&
                   tensor.ndim() == 2 &&
                   tensor.size(0) > 0 &&
                   tensor.shape()[1] == 3 &&
                   tensor.dtype() == core::DataType::Float32;
        }

        [[nodiscard]] std::vector<float> matrix4_tensor_data(const glm::mat4& matrix) {
            return {
                matrix[0][0], matrix[1][0], matrix[2][0], matrix[3][0],
                matrix[0][1], matrix[1][1], matrix[2][1], matrix[3][1],
                matrix[0][2], matrix[1][2], matrix[2][2], matrix[3][2],
                matrix[0][3], matrix[1][3], matrix[2][3], matrix[3][3]};
        }

        [[nodiscard]] std::vector<float> matrix3_tensor_data(const glm::mat3& matrix) {
            return {
                matrix[0][0], matrix[1][0], matrix[2][0],
                matrix[0][1], matrix[1][1], matrix[2][1],
                matrix[0][2], matrix[1][2], matrix[2][2]};
        }

        void transform_position_tensor(core::Tensor& positions, const glm::mat4& transform) {
            if (!is_float_nx3(positions))
                return;

            const auto point_count = static_cast<size_t>(positions.size(0));
            const auto device = positions.device();
            const auto transform_tensor =
                core::Tensor::from_vector(matrix4_tensor_data(transform), core::TensorShape({4, 4}), device);
            const auto ones = core::Tensor::ones({point_count, 1}, device);
            const auto transformed = transform_tensor.mm(positions.cat(ones, 1).t()).t();
            positions = transformed.slice(1, 0, 3).contiguous();
        }

        void transform_direction_tensor(core::Tensor& directions, const glm::mat3& transform) {
            if (!is_float_nx3(directions))
                return;

            const auto device = directions.device();
            const auto transform_tensor =
                core::Tensor::from_vector(matrix3_tensor_data(transform), core::TensorShape({3, 3}), device);
            directions = transform_tensor.mm(directions.t()).t().contiguous();
        }

        [[nodiscard]] bool has_bakeable_payload(const core::SceneNode& node) {
            return (node.type == core::NodeType::SPLAT && node.model) ||
                   (node.type == core::NodeType::POINTCLOUD && node.point_cloud) ||
                   (node.type == core::NodeType::MESH && node.mesh);
        }

        void bake_point_cloud_transform(core::PointCloud& point_cloud, const glm::mat4& transform) {
            transform_position_tensor(point_cloud.means, transform);

            if (point_cloud.normals.is_valid()) {
                const glm::mat3 normal_transform = glm::transpose(glm::inverse(glm::mat3(transform)));
                transform_direction_tensor(point_cloud.normals, normal_transform);
            }
        }

        void bake_mesh_transform(core::MeshData& mesh, const glm::mat4& transform) {
            transform_position_tensor(mesh.vertices, transform);

            if (mesh.normals.is_valid()) {
                const glm::mat3 normal_transform = glm::transpose(glm::inverse(glm::mat3(transform)));
                transform_direction_tensor(mesh.normals, normal_transform);
            }

            mesh.mark_dirty();
        }

        lfs::Error bake_error(const lfs::ErrorCode code, std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .severity = lfs::Severity::Error,
                .retryability = lfs::Retryability::NotRetryable,
                .operation_id = {},
                .user_message = message,
                .detail = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = {},
                .native = std::nullopt,
            });
        }

        [[nodiscard]] lfs::Result<void> copy_tensor_preserving_storage(core::Tensor& dst,
                                                                       const core::Tensor& src,
                                                                       const std::string_view name) {
            if (dst.shape() != src.shape()) {
                return lfs::Result<void>::failure(bake_error(lfs::ErrorCode::Internal, "Bake produced incompatible " + std::string(name) + " tensor shape"));
            }

            dst.copy_from(src);
            return {};
        }

        void preserve_child_world_transforms(SceneManager& scene_manager,
                                             const core::SceneNode& node,
                                             const glm::mat4& parent_local_transform) {
            auto& scene = scene_manager.getScene();
            const auto child_ids = node.children;
            for (const core::NodeId child_id : child_ids) {
                const auto* const child = scene.getNodeById(child_id);
                if (!child)
                    continue;

                scene_manager.setNodeTransform(child->name, parent_local_transform * child->local_transform.get());
            }
        }

        std::string canonical_gaussian_field_name(std::string_view field_name) {
            if (field_name == "means")
                return "means";
            if (field_name == "scales" || field_name == "scaling" || field_name == "scaling_raw")
                return "scaling_raw";
            if (field_name == "rotations" || field_name == "rotation" || field_name == "rotation_raw")
                return "rotation_raw";
            if (field_name == "opacities" || field_name == "opacity" || field_name == "opacity_raw")
                return "opacity_raw";
            if (field_name == "sh0")
                return "sh0";
            if (field_name == "shN")
                return "shN";
            return {};
        }

        core::Tensor* resolve_gaussian_field(core::SplatData& splat_data, std::string_view field_name) {
            const auto canonical = canonical_gaussian_field_name(field_name);
            if (canonical == "means")
                return &splat_data.means_raw();
            if (canonical == "scaling_raw")
                return &splat_data.scaling_raw();
            if (canonical == "rotation_raw")
                return &splat_data.rotation_raw();
            if (canonical == "opacity_raw")
                return &splat_data.opacity_raw();
            if (canonical == "sh0")
                return &splat_data.sh0_raw();
            if (canonical == "shN")
                return &splat_data.shN_raw();
            return nullptr;
        }

        std::string gaussian_field_label(std::string_view canonical_field_name) {
            if (canonical_field_name == "means")
                return "Edit Means";
            if (canonical_field_name == "scaling_raw")
                return "Edit Scale";
            if (canonical_field_name == "rotation_raw")
                return "Edit Rotation";
            if (canonical_field_name == "opacity_raw")
                return "Edit Opacity";
            if (canonical_field_name == "sh0")
                return "Edit SH0";
            if (canonical_field_name == "shN")
                return "Edit SHN";
            return "Edit Gaussian Field";
        }

        size_t gaussian_field_row_width(const core::Tensor& field) {
            const auto dims = field.shape().dims();
            size_t row_width = 1;
            for (size_t axis = 1; axis < dims.size(); ++axis)
                row_width *= dims[axis];
            return row_width;
        }

        std::expected<void, std::string> validate_gaussian_field_values(
            const std::string_view canonical_field_name,
            const std::vector<float>& values,
            const size_t row_width) {
            float absolute_limit = 1.0e6f;
            if (canonical_field_name == "means") {
                absolute_limit = 1.0e12f;
            } else if (canonical_field_name == "scaling_raw" ||
                       canonical_field_name == "opacity_raw") {
                // exp()/sigmoid() consume these raw parameters. Keep edits in a range
                // where the downstream transform remains numerically meaningful.
                absolute_limit = 80.0f;
            }

            for (const float value : values) {
                if (!std::isfinite(value))
                    return std::unexpected("Gaussian field values must be finite");
                if (std::abs(value) > absolute_limit) {
                    return std::unexpected(
                        "Gaussian field value exceeds the safe range for " +
                        std::string(canonical_field_name));
                }
            }

            if (canonical_field_name == "rotation_raw") {
                if (row_width != 4)
                    return std::unexpected("Rotation tensor rows must contain four values");
                for (size_t offset = 0; offset < values.size(); offset += row_width) {
                    double norm_squared = 0.0;
                    for (size_t component = 0; component < row_width; ++component) {
                        const double value = values[offset + component];
                        norm_squared += value * value;
                    }
                    // Raw training quaternions need not be unit length because readers
                    // normalize them, but a zero row has no defined orientation.
                    if (norm_squared < 1.0e-24)
                        return std::unexpected("Rotation quaternion must be non-zero");
                }
            }

            return {};
        }

        bool normalize_rotation_basis(glm::vec3& col0,
                                      glm::vec3& col1,
                                      glm::vec3& col2,
                                      glm::vec3& scale) {
            scale.x = glm::length(col0);
            scale.y = glm::length(col1);
            scale.z = glm::length(col2);

            if (scale.x > kTransformEpsilon)
                col0 /= scale.x;
            if (scale.y > kTransformEpsilon)
                col1 /= scale.y;
            if (scale.z > kTransformEpsilon)
                col2 /= scale.z;

            if (scale.x <= kTransformEpsilon ||
                scale.y <= kTransformEpsilon ||
                scale.z <= kTransformEpsilon) {
                return false;
            }

            if (glm::dot(col0, glm::cross(col1, col2)) < 0.0f) {
                scale.x = -scale.x;
                col0 = -col0;
            }

            return true;
        }

        std::expected<TransformTargetSelection, std::string> filter_editable_transform_targets(
            const SceneManager& scene_manager,
            const std::vector<std::string>& names,
            const std::optional<std::string>& /*requested_node*/) {
            const auto& scene = scene_manager.getScene();
            TransformTargetSelection selection;
            selection.requested_names = names;
            selection.editable_names.reserve(names.size());

            for (const auto& name : names) {
                const auto* const node = scene.getNode(name);
                if (!node)
                    return std::unexpected("Node not found: " + name);

                if (!isTransformableNodeType(node->type)) {
                    selection.found_untransformable = true;
                    continue;
                }

                if (scene_manager.getScene().isNodeEffectivelyLocked(node->id)) {
                    selection.found_locked = true;
                    continue;
                }

                selection.editable_names.push_back(name);
            }

            return selection;
        }

        std::string format_transform_target_error(const TransformTargetSelection& selection,
                                                  const std::optional<std::string>& requested_node,
                                                  const TransformTargetPolicy policy) {
            if (requested_node) {
                if (selection.found_locked)
                    return "Node is locked: " + *requested_node;
                if (selection.found_untransformable)
                    return "Node cannot be transformed: " + *requested_node;
            }

            if (policy == TransformTargetPolicy::RequireAllEditable) {
                const bool has_editable = !selection.editable_names.empty();
                if (selection.found_locked && selection.found_untransformable)
                    return "selection contains locked or unsupported nodes";
                if (selection.found_locked)
                    return has_editable ? "selection contains locked nodes" : "selection is locked";
                if (selection.found_untransformable)
                    return has_editable ? "selection contains unsupported nodes" : "select parent node";
                return "No transform targets provided";
            }

            if (selection.found_locked && selection.found_untransformable)
                return "No editable transformable nodes selected";
            if (selection.found_locked)
                return "No editable nodes selected";
            if (selection.found_untransformable)
                return "Selected nodes cannot be transformed";
            return "No transform targets provided";
        }

        std::optional<glm::vec3> compute_transform_targets_center(const SceneManager& scene_manager,
                                                                  const std::vector<std::string>& targets,
                                                                  const bool world_space) {
            if (targets.empty())
                return std::nullopt;

            const auto& scene = scene_manager.getScene();
            glm::vec3 total_min(std::numeric_limits<float>::max());
            glm::vec3 total_max(std::numeric_limits<float>::lowest());
            bool has_bounds = false;

            const auto expand_bounds = [&](const glm::vec3& point) {
                total_min = glm::min(total_min, point);
                total_max = glm::max(total_max, point);
                has_bounds = true;
            };

            for (const auto& name : targets) {
                const auto* const node = scene.getNode(name);
                if (!node)
                    continue;

                glm::vec3 local_min, local_max;
                if (!scene.getNodeBounds(node->id, local_min, local_max))
                    continue;

                if (!world_space) {
                    expand_bounds(local_min);
                    expand_bounds(local_max);
                    continue;
                }

                const glm::mat4 world_transform = scene_coords::nodeVisualizerWorldTransform(scene, node->id);
                const glm::vec3 corners[8] = {
                    {local_min.x, local_min.y, local_min.z},
                    {local_max.x, local_min.y, local_min.z},
                    {local_min.x, local_max.y, local_min.z},
                    {local_max.x, local_max.y, local_min.z},
                    {local_min.x, local_min.y, local_max.z},
                    {local_max.x, local_min.y, local_max.z},
                    {local_min.x, local_max.y, local_max.z},
                    {local_max.x, local_max.y, local_max.z}};
                for (const auto& corner : corners)
                    expand_bounds(glm::vec3(world_transform * glm::vec4(corner, 1.0f)));
            }

            if (!has_bounds)
                return std::nullopt;
            return (total_min + total_max) * 0.5f;
        }

        std::expected<void, std::string> set_visualizer_world_transform(SceneManager& scene_manager,
                                                                        const std::string& name,
                                                                        const glm::mat4& visualizer_world_transform) {
            const auto local_transform =
                scene_coords::nodeLocalTransformFromVisualizerWorld(scene_manager.getScene(), name, visualizer_world_transform);
            if (!local_transform) {
                if (!scene_manager.getScene().getNode(name))
                    return std::unexpected("Node not found: " + name);
                return std::unexpected(
                    "Cannot transform '" + name + "': parent transform cannot preserve a finite world transform");
            }

            if (!scene_manager.setNodeTransform(name, *local_transform))
                return std::unexpected("Cannot transform '" + name + "': node is locked");
            return {};
        }

        std::vector<std::string> top_level_transform_targets(
            const core::Scene& scene,
            const std::vector<std::string>& targets) {
            std::unordered_set<core::NodeId> selected_ids;
            selected_ids.reserve(targets.size());
            for (const auto& name : targets) {
                if (const auto* const node = scene.getNode(name))
                    selected_ids.insert(node->id);
            }

            std::vector<std::string> top_level_names;
            top_level_names.reserve(targets.size());
            std::unordered_set<core::NodeId> emitted_ids;
            emitted_ids.reserve(targets.size());
            for (const auto& name : targets) {
                const auto* const node = scene.getNode(name);
                if (!node) {
                    top_level_names.push_back(name);
                    continue;
                }
                if (!emitted_ids.insert(node->id).second)
                    continue;

                bool ancestor_selected = false;
                for (core::NodeId parent_id = node->parent_id; parent_id != core::NULL_NODE;) {
                    if (selected_ids.contains(parent_id)) {
                        ancestor_selected = true;
                        break;
                    }
                    const auto* const parent = scene.getNodeById(parent_id);
                    parent_id = parent ? parent->parent_id : core::NULL_NODE;
                }
                if (!ancestor_selected)
                    top_level_names.push_back(name);
            }
            return top_level_names;
        }

        core::NodeId find_attached_child_node(const core::Scene& scene,
                                              const core::NodeId parent_id,
                                              const core::NodeType type) {
            if (parent_id == core::NULL_NODE)
                return core::NULL_NODE;

            const auto* const parent = scene.getNodeById(parent_id);
            if (!parent)
                return core::NULL_NODE;

            for (const core::NodeId child_id : parent->children) {
                const auto* const child = scene.getNodeById(child_id);
                // A point cloud's secondary Crop is addressed by its own name, never through the owner.
                if (child && child->type == type && child->cropRole().value_or(core::CropRole::Primary) == core::CropRole::Primary)
                    return child_id;
            }

            return core::NULL_NODE;
        }

    } // namespace

    lfs::Result<void> bakeSplatTransformPreservingStorage(
        core::SplatData& model,
        const glm::mat4& transform) {
        try {
            const bool sh_f16_storage = model.shN_raw().is_valid() &&
                                        model.shN_raw().dtype() == core::DataType::Float16; // q16 or IEEE-f16
            const bool rotates_sh = has_significant_rotation(transform);

            core::SplatData transformed(
                model.get_max_sh_degree(),
                model.means_raw().clone(),
                model.sh0_raw().clone(),
                sh_f16_storage
                    ? (rotates_sh ? model.shN_canonical() : core::Tensor{})
                    : (model.shN_raw().is_valid() ? model.shN_raw().clone() : core::Tensor{}),
                model.scaling_raw().clone(),
                model.rotation_raw().clone(),
                model.opacity_raw().clone(),
                model.get_scene_scale(),
                (sh_f16_storage && rotates_sh)
                    ? core::SplatData::ShNLayout::Canonical
                    : core::SplatData::ShNLayout::Swizzled);
            transformed.set_active_sh_degree(model.get_active_sh_degree());
            transformed.temporal_rows = model.temporal_rows;
            transformed.temporal_time_range = model.temporal_time_range;

            core::transform(transformed, transform);

            if (auto result = copy_tensor_preserving_storage(model.means_raw(), transformed.means_raw(), "means"); !result)
                return result;
            if (auto result = copy_tensor_preserving_storage(model.scaling_raw(), transformed.scaling_raw(), "scaling"); !result)
                return result;
            if (auto result = copy_tensor_preserving_storage(model.rotation_raw(), transformed.rotation_raw(), "rotation"); !result)
                return result;
            if (rotates_sh) {
                if (auto result = copy_tensor_preserving_storage(model.sh0_raw(), transformed.sh0_raw(), "sh0"); !result)
                    return result;
            }
            if (sh_f16_storage && rotates_sh) {
                lfs::training::LiveModelMutationGuard mutation_scope("transform.bake");
                const bool expanded = lfs::training::sh_value::ensure_shN_fp32_for_mutation(model);
                lfs::training::sh_value::ShNCommitGuard commit_guard(model, expanded, "transform.bake");
                if (!expanded)
                    return lfs::Result<void>::failure(bake_error(lfs::ErrorCode::FailedPrecondition, "Bake could not expand quantized shN for mutation"));
                if (auto result = copy_tensor_preserving_storage(model.shN_raw(), transformed.shN_raw(), "shN"); !result)
                    return result;
                lfs::training::sh_value::commit_shN_after_mutation(model);
                if (model.has_tensor_allocator() && !lfs::io::splatTensorsRendererReady(model)) {
                    LOG_WARN("transform.bake: shN storage left renderer-degraded after bake");
                }
            } else if (!sh_f16_storage && model.shN_raw().is_valid() &&
                       transformed.shN_raw().is_valid()) {
                if (auto result = copy_tensor_preserving_storage(model.shN_raw(), transformed.shN_raw(), "shN"); !result)
                    return result;
            }

            model.temporal_rows = std::move(transformed.temporal_rows);
            model.set_scene_scale(transformed.get_scene_scale());
        } catch (const std::exception& exc) {
            // LFS-CENSUS-OK(empty-catch): bake exceptions are converted to a typed error.
            return lfs::Result<void>::failure(bake_error(lfs::ErrorCode::Internal, std::string("Failed to bake splat transform: ") + exc.what()));
        }

        return {};
    }

    TransformComponents decomposeTransform(const glm::mat4& matrix) {
        TransformComponents result;
        result.translation = glm::vec3(matrix[3]);

        glm::vec3 col0 = glm::vec3(matrix[0]);
        glm::vec3 col1 = glm::vec3(matrix[1]);
        glm::vec3 col2 = glm::vec3(matrix[2]);

        const bool have_rotation_basis = normalize_rotation_basis(col0, col1, col2, result.scale);
        if (have_rotation_basis) {
            const glm::mat3 rotation_matrix(col0, col1, col2);
            glm::extractEulerAngleXYZ(glm::mat4(rotation_matrix), result.rotation.x, result.rotation.y, result.rotation.z);
        }

        return result;
    }

    glm::mat4 composeTransform(const TransformComponents& components) {
        const glm::mat4 translation = glm::translate(glm::mat4(1.0f), components.translation);
        const glm::mat4 rotation = glm::eulerAngleXYZ(components.rotation.x, components.rotation.y, components.rotation.z);
        const glm::mat4 scale = glm::scale(glm::mat4(1.0f), components.scale);
        return translation * rotation * scale;
    }

    SelectionSnapshot getSelectionSnapshot(const core::Scene& scene, const int max_indices) {
        SelectionSnapshot snapshot;

        const auto mask = scene.getSelectionMask();
        if (!mask)
            return snapshot;

        auto mask_vec = mask->to_vector_uint8();
        for (size_t i = 0; i < mask_vec.size(); ++i) {
            if (mask_vec[i] == 0)
                continue;

            ++snapshot.selected_count;
            if (static_cast<int>(snapshot.indices.size()) < max_indices)
                snapshot.indices.push_back(static_cast<int64_t>(i));
        }

        snapshot.truncated = snapshot.selected_count > static_cast<int64_t>(snapshot.indices.size());
        return snapshot;
    }

    std::expected<void, std::string> clearGaussianSelection(SceneManager& scene_manager) {
        scene_manager.deselectAllGaussians();
        return {};
    }

    std::expected<void, std::string> clearNodeSelection(SceneManager& scene_manager) {
        scene_manager.clearSelection();
        return {};
    }

    std::expected<void, std::string> selectNode(SceneManager& scene_manager,
                                                const std::string& name,
                                                const std::string_view mode) {
        if (!scene_manager.getScene().getNode(name))
            return std::unexpected("Node not found: " + name);

        if (mode == "add") {
            scene_manager.addToSelection(name);
            return {};
        }
        if (mode != "replace")
            return std::unexpected("Unsupported node selection mode: " + std::string(mode));

        scene_manager.selectNode(name);
        return {};
    }

    std::expected<void, std::string> selectNodes(SceneManager& scene_manager,
                                                 const std::vector<std::string>& names,
                                                 const std::string_view mode) {
        for (const auto& name : names) {
            if (!scene_manager.getScene().getNode(name))
                return std::unexpected("Node not found: " + name);
        }

        if (mode == "add") {
            for (const auto& name : names)
                scene_manager.addToSelection(name);
            return {};
        }
        if (mode == "remove") {
            for (const auto& name : names)
                scene_manager.removeFromSelection(name);
            return {};
        }
        if (mode != "replace")
            return std::unexpected("Unsupported node selection mode: " + std::string(mode));

        scene_manager.selectNodes(names);
        return {};
    }

    std::expected<std::vector<std::string>, std::string> resolveTransformTargets(
        const SceneManager& scene_manager,
        const std::optional<std::string>& requested_node) {
        if (requested_node) {
            if (!scene_manager.getScene().getNode(*requested_node))
                return std::unexpected("Node not found: " + *requested_node);
            return std::vector<std::string>{*requested_node};
        }

        auto names = scene_manager.getSelectedNodeNames();
        if (names.empty())
            return std::unexpected("No node specified and no node selected");
        return names;
    }

    std::expected<ResolvedTransformTargets, std::string> resolveEditableTransformSelection(
        const SceneManager& scene_manager,
        const std::optional<std::string>& requested_node,
        const TransformTargetPolicy policy) {
        auto targets = resolveTransformTargets(scene_manager, requested_node);
        if (!targets)
            return std::unexpected(targets.error());
        auto filtered = filter_editable_transform_targets(scene_manager, *targets, requested_node);
        if (!filtered)
            return std::unexpected(filtered.error());

        const bool has_any_invalid = filtered->editable_names.size() != filtered->requested_names.size();
        if (filtered->editable_names.empty() || (policy == TransformTargetPolicy::RequireAllEditable && has_any_invalid))
            return std::unexpected(format_transform_target_error(*filtered, requested_node, policy));

        const auto local_center =
            compute_transform_targets_center(scene_manager, filtered->editable_names, false).value_or(glm::vec3(0.0f));
        const auto world_center =
            compute_transform_targets_center(scene_manager, filtered->editable_names, true).value_or(glm::vec3(0.0f));
        return ResolvedTransformTargets{
            .node_names = std::move(filtered->editable_names),
            .local_center = local_center,
            .world_center = world_center,
        };
    }

    std::expected<void, std::string> setTransform(SceneManager& scene_manager,
                                                  const std::vector<std::string>& targets,
                                                  const std::optional<glm::vec3>& translation,
                                                  const std::optional<glm::vec3>& rotation,
                                                  const std::optional<glm::vec3>& scale,
                                                  const std::string_view undo_label) {
        if (targets.empty())
            return std::unexpected("No transform targets provided");
        if (!translation && !rotation && !scale)
            return std::unexpected("At least one transform component must be provided");

        const auto transform_targets = top_level_transform_targets(scene_manager.getScene(), targets);
        auto entry = std::make_unique<vis::op::SceneSnapshot>(scene_manager, std::string(undo_label));
        entry->captureTransforms(transform_targets);

        for (const auto& name : transform_targets) {
            const auto world_transform = scene_coords::nodeVisualizerWorldTransform(scene_manager.getScene(), name);
            if (!world_transform)
                return std::unexpected("Node not found: " + name);

            auto components = decomposeTransform(*world_transform);
            glm::mat4 updated_transform = *world_transform;
            if (rotation) {
                const glm::mat3 current_rotation(glm::eulerAngleXYZ(
                    components.rotation.x, components.rotation.y, components.rotation.z));
                const glm::mat3 target_rotation(glm::eulerAngleXYZ(rotation->x, rotation->y, rotation->z));
                const glm::mat3 rotation_delta = target_rotation * glm::transpose(current_rotation);
                for (int column = 0; column < 3; ++column) {
                    const glm::vec3 basis = rotation_delta * glm::vec3(updated_transform[column]);
                    updated_transform[column] = glm::vec4(basis, 0.0f);
                }
            }
            if (scale) {
                const glm::vec3 factors(
                    std::abs(components.scale.x) > 1e-12f ? scale->x / components.scale.x : 1.0f,
                    std::abs(components.scale.y) > 1e-12f ? scale->y / components.scale.y : 1.0f,
                    std::abs(components.scale.z) > 1e-12f ? scale->z / components.scale.z : 1.0f);
                updated_transform[0] = glm::vec4(glm::vec3(updated_transform[0]) * factors.x, 0.0f);
                updated_transform[1] = glm::vec4(glm::vec3(updated_transform[1]) * factors.y, 0.0f);
                updated_transform[2] = glm::vec4(glm::vec3(updated_transform[2]) * factors.z, 0.0f);
            }
            if (translation)
                updated_transform[3] = glm::vec4(*translation, 1.0f);

            if (auto result = set_visualizer_world_transform(scene_manager, name, updated_transform); !result)
                return result;
        }

        entry->captureAfter();
        vis::op::pushSceneSnapshotIfChanged(std::move(entry));
        return {};
    }

    std::expected<void, std::string> setTransformMatrix(SceneManager& scene_manager,
                                                        const std::vector<std::string>& targets,
                                                        const glm::mat4& transform,
                                                        const std::string_view undo_label) {
        if (targets.empty())
            return std::unexpected("No transform targets provided");

        const auto transform_targets = top_level_transform_targets(scene_manager.getScene(), targets);
        auto entry = std::make_unique<vis::op::SceneSnapshot>(scene_manager, std::string(undo_label));
        entry->captureTransforms(transform_targets);

        for (const auto& name : transform_targets) {
            const auto* node = scene_manager.getScene().getNode(name);
            if (!node)
                return std::unexpected(std::format("Cannot transform '{}': node not found", name));
            if (scene_manager.getScene().isNodeEffectivelyLocked(node->id))
                return std::unexpected(std::format("Cannot transform '{}': node is locked", name));
        }

        for (const auto& name : transform_targets) {
            if (!scene_manager.setNodeTransform(name, transform))
                return std::unexpected(std::format("Cannot transform '{}': node is locked", name));
        }

        entry->captureAfter();
        vis::op::pushSceneSnapshotIfChanged(std::move(entry));
        return {};
    }

    std::expected<void, std::string> translateNodes(SceneManager& scene_manager,
                                                    const std::vector<std::string>& targets,
                                                    const glm::vec3& value,
                                                    const std::string_view undo_label) {
        if (targets.empty())
            return std::unexpected("No transform targets provided");

        const auto transform_targets = top_level_transform_targets(scene_manager.getScene(), targets);
        auto entry = std::make_unique<vis::op::SceneSnapshot>(scene_manager, std::string(undo_label));
        entry->captureTransforms(transform_targets);

        for (const auto& name : transform_targets) {
            const auto world_transform = scene_coords::nodeVisualizerWorldTransform(scene_manager.getScene(), name);
            if (!world_transform)
                return std::unexpected("Node not found: " + name);

            glm::mat4 translated_world = *world_transform;
            translated_world[3] += glm::vec4(value, 0.0f);
            if (auto result = set_visualizer_world_transform(scene_manager, name, translated_world); !result)
                return result;
        }

        entry->captureAfter();
        vis::op::pushSceneSnapshotIfChanged(std::move(entry));
        return {};
    }

    std::expected<void, std::string> rotateNodes(SceneManager& scene_manager,
                                                 const std::vector<std::string>& targets,
                                                 const glm::vec3& value,
                                                 const std::string_view undo_label) {
        if (targets.empty())
            return std::unexpected("No transform targets provided");

        const auto transform_targets = top_level_transform_targets(scene_manager.getScene(), targets);
        auto entry = std::make_unique<vis::op::SceneSnapshot>(scene_manager, std::string(undo_label));
        entry->captureTransforms(transform_targets);

        const glm::mat4 rotation_delta = glm::eulerAngleXYZ(value.x, value.y, value.z);
        for (const auto& name : transform_targets) {
            const auto world_transform = scene_coords::nodeVisualizerWorldTransform(scene_manager.getScene(), name);
            if (!world_transform)
                return std::unexpected("Node not found: " + name);

            glm::mat4 rotated_world = *world_transform;
            const glm::mat3 rotated_basis = glm::mat3(rotation_delta) * glm::mat3(*world_transform);
            rotated_world[0] = glm::vec4(rotated_basis[0], 0.0f);
            rotated_world[1] = glm::vec4(rotated_basis[1], 0.0f);
            rotated_world[2] = glm::vec4(rotated_basis[2], 0.0f);
            if (auto result = set_visualizer_world_transform(scene_manager, name, rotated_world); !result)
                return result;
        }

        entry->captureAfter();
        vis::op::pushSceneSnapshotIfChanged(std::move(entry));
        return {};
    }

    std::expected<void, std::string> scaleNodes(SceneManager& scene_manager,
                                                const std::vector<std::string>& targets,
                                                const glm::vec3& value,
                                                const std::string_view undo_label) {
        if (targets.empty())
            return std::unexpected("No transform targets provided");
        const bool identity_scale = value == glm::vec3(1.0f);
        if (identity_scale) {
            for (const auto& name : targets) {
                const auto* const node = scene_manager.getScene().getNode(name);
                if (!node)
                    return std::unexpected("Node not found: " + name);
                if (scene_manager.getScene().isNodeEffectivelyLocked(node->id))
                    return std::unexpected("Cannot transform '" + name + "': node is locked");
            }
            return {};
        }

        const auto transform_targets = top_level_transform_targets(scene_manager.getScene(), targets);
        auto entry = std::make_unique<vis::op::SceneSnapshot>(scene_manager, std::string(undo_label));
        entry->captureTransforms(transform_targets);

        for (const auto& name : transform_targets) {
            const auto world_transform = scene_coords::nodeVisualizerWorldTransform(scene_manager.getScene(), name);
            if (!world_transform)
                return std::unexpected("Node not found: " + name);

            glm::mat4 scaled_world = *world_transform;
            for (int column = 0; column < 3; ++column) {
                glm::vec3 basis = glm::vec3(scaled_world[column]) * value;
                scaled_world[column] = glm::vec4(basis, 0.0f);
            }
            if (auto result = set_visualizer_world_transform(scene_manager, name, scaled_world); !result)
                return result;
        }

        entry->captureAfter();
        vis::op::pushSceneSnapshotIfChanged(std::move(entry));
        return {};
    }

    std::expected<std::vector<std::string>, std::string> applyVisualizerWorldDelta(
        SceneManager& scene_manager,
        const std::vector<std::string>& targets,
        const glm::mat4& delta,
        const std::string_view undo_label) {
        const auto& scene = scene_manager.getScene();
        const auto transform_targets = top_level_transform_targets(scene, targets);
        if (transform_targets.empty())
            return std::unexpected("No unlocked transformable scene nodes found");

        for (const auto& name : transform_targets) {
            const auto* const node = scene.getNode(name);
            if (!node)
                return std::unexpected("Node not found: " + name);
            if (scene.isNodeEffectivelyLocked(node->id))
                return std::unexpected("Cannot transform '" + name + "': node is locked");
        }

        std::vector<glm::mat4> local_transforms;
        local_transforms.reserve(transform_targets.size());
        for (const auto& name : transform_targets) {
            const auto world_transform = scene_coords::nodeVisualizerWorldTransform(scene, name);
            const auto local = scene_coords::nodeLocalTransformFromVisualizerWorld(
                scene, name, delta * *world_transform);
            if (!local)
                return std::unexpected("Cannot transform '" + name + "': parent transform cannot preserve a finite world transform");
            local_transforms.push_back(*local);
        }

        auto entry = std::make_unique<vis::op::SceneSnapshot>(scene_manager, std::string(undo_label));
        entry->captureTransforms(transform_targets);
        // All targets are validated before this synchronous scene-owner-thread batch.
        for (std::size_t i = 0; i < transform_targets.size(); ++i)
            scene_manager.setNodeTransform(transform_targets[i], local_transforms[i]);

        entry->captureAfter();
        vis::op::pushSceneSnapshotIfChanged(std::move(entry));

        return transform_targets;
    }

    std::expected<size_t, std::string> bakeNodeTransforms(SceneManager& scene_manager,
                                                          const std::vector<std::string>& targets,
                                                          const std::string_view undo_label) {
        // Headless callers can run before the locale bundles have been loaded.
        const auto rejection = [](const char* key, const char* fallback) {
            const auto& locale = lfs::event::LocalizationManager::getInstance();
            return std::string(locale.hasKey(key) ? locale.get(key) : fallback);
        };
        if (targets.empty())
            return std::unexpected(rejection("transform.bake_empty", "No transform targets provided"));

        if (const auto* const trainer = scene_manager.getTrainerManager();
            trainer && (trainer->isTrainingActive() || trainer->isCompletionPending())) {
            return std::unexpected(rejection("transform.bake_training",
                                             "Cannot bake node transforms while training is active or stopping. Stop training and wait for completion first."));
        }

        auto& scene = scene_manager.getScene();
        std::vector<std::string> bake_names;
        std::vector<std::string> sequence_names;
        std::vector<std::string> dataset_transform_names;
        bake_names.reserve(targets.size());

        for (const auto& name : targets) {
            const auto* const node = scene.getNode(name);
            if (!node)
                return std::unexpected(rejection("transform.bake_missing", "Node not found") + ": " + name);
            if (!isTransformableNodeType(node->type) || scene_manager.getScene().isNodeEffectivelyLocked(node->id))
                continue;

            if (node->type == core::NodeType::DATASET) {
                // A dataset has no payload of its own: its transform is pushed into the
                // bakeable children, which are then baked like any other selected node.
                const glm::mat4 dataset_transform = node->local_transform.get();
                if (is_identity_transform(dataset_transform))
                    continue;

                struct DescendantState {
                    bool has_camera = false;
                    bool has_locked = false;
                    bool has_sequence = false;
                };
                const auto inspect_descendants = [&](const auto& self,
                                                     const core::SceneNode& parent) -> DescendantState {
                    DescendantState result;
                    for (const core::NodeId child_id : parent.children) {
                        const auto* const child = scene.getNodeById(child_id);
                        if (!child)
                            continue;
                        const auto nested = self(self, *child);
                        result.has_camera |= nested.has_camera || child->type == core::NodeType::CAMERA ||
                                             child->type == core::NodeType::CAMERA_GROUP;
                        result.has_locked |= nested.has_locked || scene.isNodeEffectivelyLocked(child->id);
                        result.has_sequence |= nested.has_sequence || child->type == core::NodeType::PLY_SEQUENCE;
                    }
                    return result;
                };
                const auto [has_camera, has_locked, has_sequence] = inspect_descendants(inspect_descendants, *node);
                if (has_camera) {
                    return std::unexpected(rejection("transform.bake_cameras",
                                                     "Cannot bake a dataset transform while it contains cameras: camera extrinsics are not transformed by this operation"));
                }
                if (has_locked)
                    return std::unexpected(rejection("transform.bake_children", "Cannot bake a dataset transform while it contains locked children"));

                std::vector<std::string> child_names;
                for (const core::NodeId child_id : node->children) {
                    const auto* const child = scene.getNodeById(child_id);
                    if (!child || !has_bakeable_payload(*child) || scene.isNodeEffectivelyLocked(child->id))
                        continue;

                    if (child->model && child->model->get_max_sh_degree() > 3 &&
                        has_significant_rotation(dataset_transform * child->local_transform.get())) {
                        return std::unexpected(rejection("transform.bake_sh", "Cannot bake rotated SH degree > 3 splat node") + ": " + child->name);
                    }
                    child_names.push_back(child->name);
                }
                if (child_names.empty() && !has_sequence)
                    continue;

                // A dataset with streaming descendants needs transform-only history
                // for the container, plus payload history for the splats actually baked.
                auto& container_names = has_sequence ? dataset_transform_names : bake_names;
                if (std::ranges::find(container_names, name) == container_names.end())
                    container_names.push_back(name);
                for (const auto& child_name : child_names) {
                    if (std::ranges::find(bake_names, child_name) == bake_names.end())
                        bake_names.push_back(child_name);
                }
                continue;
            }

            if (node->type == core::NodeType::PLY_SEQUENCE) {
                if (is_identity_transform(node->local_transform.get()) || node->children.empty())
                    continue;
                for (const auto child_id : node->children) {
                    if (scene.isNodeEffectivelyLocked(child_id))
                        return std::unexpected(rejection("transform.bake_frames", "Cannot bake a PLY sequence transform while it contains locked frames"));
                }
                if (std::ranges::find(sequence_names, name) == sequence_names.end())
                    sequence_names.push_back(name);
                continue;
            }

            if (!has_bakeable_payload(*node))
                continue;

            const glm::mat4 local_transform = node->local_transform.get();
            if (is_identity_transform(local_transform))
                continue;

            if (node->model && node->model->get_max_sh_degree() > 3 && has_significant_rotation(local_transform)) {
                return std::unexpected(rejection("transform.bake_sh", "Cannot bake rotated SH degree > 3 splat node") + ": " + name);
            }

            if (std::ranges::find(bake_names, name) == bake_names.end())
                bake_names.push_back(name);
        }

        // Parent transforms must be applied before selected descendants so a
        // selection order such as [Model, Dataset] still bakes both transforms.
        const auto depth = [&](const std::string& name) {
            size_t value = 0;
            const auto* node = scene.getNode(name);
            while (node && node->parent_id != core::NULL_NODE) {
                ++value;
                node = scene.getNodeById(node->parent_id);
            }
            return value;
        };
        std::ranges::stable_sort(bake_names, {}, depth);
        std::ranges::stable_sort(dataset_transform_names, {}, depth);

        // Container transforms are pushed down before their children are baked.
        // Validate temporal payloads first so a mixed selection cannot be applied partially.
        for (const auto& name : bake_names) {
            const auto* node = scene.getNode(name);
            if (!node->model || !node->model->has_temporal_motion())
                continue;
            glm::mat4 transform = node->local_transform.get();
            for (auto parent_id = node->parent_id; parent_id != core::NULL_NODE;) {
                const auto* parent = scene.getNodeById(parent_id);
                if (!parent ||
                    (std::ranges::find(bake_names, parent->name) == bake_names.end() &&
                     std::ranges::find(dataset_transform_names, parent->name) == dataset_transform_names.end()))
                    break;
                transform = parent->local_transform.get() * transform;
                parent_id = parent->parent_id;
            }
            if (!core::supports_temporal_splat_transform(transform))
                return std::unexpected(rejection("transform.bake_motion", "Cannot bake non-uniform or reflected scale into temporal motion") + ": " + name);
        }

        if (bake_names.empty() && sequence_names.empty() && dataset_transform_names.empty())
            return std::unexpected(rejection("transform.bake_empty", "No bakeable node transforms selected"));

        const auto transfer_container_transforms = [&](const std::vector<std::string>& names) {
            auto transform_names = names;
            for (const auto& name : names) {
                for (const auto id : scene.getNode(name)->children) {
                    if (const auto* child = scene.getNodeById(id))
                        transform_names.push_back(child->name);
                }
            }
            auto entry = std::make_unique<op::SceneSnapshot>(scene_manager, std::string(undo_label));
            entry->captureTransforms(transform_names);
            for (const auto& name : names) {
                const auto* node = scene.getNode(name);
                preserve_child_world_transforms(scene_manager, *node, node->local_transform.get());
                scene_manager.setNodeTransform(name, glm::mat4(1.0f));
            }
            entry->captureAfter();
            op::pushSceneSnapshotIfChanged(std::move(entry));
        };

        std::optional<op::TransactionGuard> transaction;
        if (!bake_names.empty() || (!dataset_transform_names.empty() && !sequence_names.empty()))
            transaction.emplace(std::string(undo_label));

        if (!dataset_transform_names.empty())
            transfer_container_transforms(dataset_transform_names);

        const bool bakes_sequence_frame = std::ranges::any_of(bake_names, [&](const std::string& name) {
            for (const auto* parent = scene.getNodeById(scene.getNode(name)->parent_id);
                 parent; parent = scene.getNodeById(parent->parent_id)) {
                if (parent->type == core::NodeType::PLY_SEQUENCE)
                    return true;
            }
            return false;
        });
        const op::SceneGraphCaptureOptions history_options{
            .mode = op::SceneGraphCaptureMode::FULL,
            .include_selected_nodes = true,
            .include_scene_context = false,
            .scoped_topology = !sequence_names.empty() || !dataset_transform_names.empty() || bakes_sequence_frame,
            .preserve_stream_frame_visibility = bakes_sequence_frame,
        };
        op::SceneGraphStateSnapshot before;
        if (!bake_names.empty())
            before = op::SceneGraphPatchEntry::captureState(scene_manager, bake_names, history_options);

        const auto record_bake_history = [&] {
            scene.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
            auto after = op::SceneGraphPatchEntry::captureState(scene_manager, bake_names, history_options);
            op::undoHistory().push(std::make_unique<op::SceneGraphPatchEntry>(
                scene_manager, std::string(undo_label), std::move(before), std::move(after)));
        };

        size_t baked_count = dataset_transform_names.size();
        for (const auto& name : bake_names) {
            auto* const node = scene.getMutableNode(name);
            if (!node)
                continue;

            const glm::mat4 local_transform = node->local_transform.get();
            if (node->type == core::NodeType::DATASET) {
                // Children are baked in later iterations, after their local transforms include this one.
                preserve_child_world_transforms(scene_manager, *node, local_transform);
                scene_manager.setNodeTransform(name, glm::mat4(1.0f));
                continue;
            }
            if (node->model) {
                if (auto result = bakeSplatTransformPreservingStorage(*node->model, local_transform); !result) {
                    // Undo baked payloads before undoing any container transforms.
                    record_bake_history();
                    transaction->rollback();
                    return std::unexpected(std::string(result.error().user_message()));
                }
            } else if (node->point_cloud) {
                bake_point_cloud_transform(*node->point_cloud, local_transform);
            } else if (node->mesh) {
                bake_mesh_transform(*node->mesh, local_transform);
            } else {
                continue;
            }
            ++baked_count;
            scene.markPayloadDiverged(node->id);

            preserve_child_world_transforms(scene_manager, *node, local_transform);
            scene_manager.setNodeTransform(name, glm::mat4(1.0f));
        }

        if (!bake_names.empty())
            record_bake_history();

        if (!sequence_names.empty()) {
            // Undo only the transforms. Frame residency and visibility belong to the player.
            transfer_container_transforms(sequence_names);
            baked_count += sequence_names.size();
        }

        if (transaction)
            transaction->commit();
        return baked_count;
    }

    std::expected<void, std::string> writeGaussianField(SceneManager& scene_manager,
                                                        RenderingManager* rendering_manager,
                                                        const std::string& node_name,
                                                        const std::string_view field_name,
                                                        const std::vector<int>& indices,
                                                        const std::vector<float>& values) {
        auto& scene = scene_manager.getScene();
        auto* const node = scene.getMutableNode(node_name);
        if (!node || !node->model)
            return std::unexpected("Gaussian node not found: " + node_name);

        if (scene.isNodeEffectivelyLocked(node->id))
            return std::unexpected("Cannot edit '" + node_name + "': node is locked");

        const auto canonical_field_name = canonical_gaussian_field_name(field_name);
        if (canonical_field_name.empty())
            return std::unexpected("Unsupported gaussian field: " + std::string(field_name));

        for (const int index : indices) {
            if (index < 0 || static_cast<size_t>(index) >= node->model->size())
                return std::unexpected("Gaussian index out of range: " + std::to_string(index));
        }
        if (indices.empty())
            return std::unexpected("At least one Gaussian index is required");
        std::unordered_set<int> unique_indices;
        unique_indices.reserve(indices.size());
        for (const int index : indices) {
            if (!unique_indices.insert(index).second)
                return std::unexpected("Gaussian indices must not contain duplicates");
        }

        // shN is stored swizzled; the API contract here is canonical [N, K, 3] writes.
        const bool is_shN = (canonical_field_name == "shN");
        core::Tensor* field = resolve_gaussian_field(*node->model, canonical_field_name);
        if (is_shN) {
            if (!node->model->shN_raw().is_valid() || node->model->shN_raw().numel() == 0 ||
                node->model->max_sh_coeffs_rest() == 0) {
                return std::unexpected("shN storage is not allocated (max sh-degree 0)");
            }
        }
        if (!field)
            return std::unexpected("Unsupported gaussian field: " + std::string(field_name));

        if (field->shape().rank() == 0)
            return std::unexpected("Gaussian tensor field has invalid rank");

        const size_t row_width = is_shN
                                     ? node->model->max_sh_coeffs_rest() * size_t{3}
                                     : gaussian_field_row_width(*field);
        if (row_width == 0 || indices.size() > std::numeric_limits<size_t>::max() / row_width)
            return std::unexpected("Gaussian field slice size exceeds the supported range");
        const size_t expected_values = row_width * indices.size();
        if (values.size() != expected_values) {
            return std::unexpected(
                "Field slice expects " + std::to_string(expected_values) +
                " values but received " + std::to_string(values.size()));
        }
        if (auto validation = validate_gaussian_field_values(
                canonical_field_name, values, row_width);
            !validation) {
            return validation;
        }

        auto shape_dims = field->shape().dims();
        if (is_shN) {
            shape_dims = {indices.size(), node->model->max_sh_coeffs_rest(), size_t{3}};
        } else {
            shape_dims[0] = indices.size();
        }

        if (is_shN && field->dtype() != core::DataType::Float32) {
            core::Tensor canon = node->model->shN_canonical();
            const auto index_tensor = core::Tensor::from_vector(indices, {indices.size()}, canon.device());
            const auto src_tensor = core::Tensor::from_vector(
                values, core::TensorShape(shape_dims), canon.device());
            core::Tensor before_rows = canon.index_select(0, index_tensor).contiguous();
            canon.index_copy_(0, index_tensor, src_tensor);
            node->model->shN_set_from_canonical(canon, node->model->means().capacity());
            scene.markPayloadDiverged(node->id);

            scene_manager.completePendingSelectionCounts();
            vis::op::undoHistory().push(std::make_unique<vis::op::ShNCanonicalRowsUndoEntry>(
                "gaussians.write",
                vis::op::UndoMetadata{
                    .id = "tensor.shN",
                    .label = gaussian_field_label(canonical_field_name),
                    .source = "mcp",
                    .scope = "tensor",
                },
                node_name,
                index_tensor.clone(),
                std::move(before_rows),
                src_tensor.clone(),
                &scene_manager));

            scene.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
            if (rendering_manager)
                rendering_manager->markDirty(vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
            return {};
        }

        const auto before = field->clone();

        const auto index_tensor = core::Tensor::from_vector(indices, {indices.size()}, field->device());
        const auto src_tensor = core::Tensor::from_vector(values, core::TensorShape(shape_dims), field->device());
        if (is_shN) {
            core::shN_swizzled_scatter_linear(
                field->ptr<float>(),
                index_tensor.ptr<int>(),
                src_tensor.ptr<float>(),
                indices.size(),
                static_cast<uint32_t>(node->model->max_sh_coeffs_rest()));
        } else {
            field->index_copy_(0, index_tensor, src_tensor);
        }
        scene.markPayloadDiverged(node->id);

        auto entry = std::make_unique<vis::op::TensorUndoEntry>(
            "gaussians.write",
            vis::op::UndoMetadata{
                .id = "tensor." + canonical_field_name,
                .label = gaussian_field_label(canonical_field_name),
                .source = "mcp",
                .scope = "tensor",
            },
            node_name + "." + canonical_field_name,
            std::move(before),
            [&scene_manager, node_name, canonical_field_name]() -> core::Tensor* {
                auto* current_node = scene_manager.getScene().getMutableNode(node_name);
                if (!current_node || !current_node->model)
                    return nullptr;
                return resolve_gaussian_field(*current_node->model, canonical_field_name);
            },
            &scene_manager);
        entry->captureAfter();
        if (entry->hasChanges())
            vis::op::undoHistory().push(std::move(entry));

        scene.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
        if (rendering_manager)
            rendering_manager->markDirty(vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
        return {};
    }

    std::expected<core::NodeId, std::string> resolveCropBoxParentId(const SceneManager& scene_manager,
                                                                    const std::optional<std::string>& requested_node) {
        const auto& scene = scene_manager.getScene();
        const auto find_child_target = [&scene](const core::SceneNode& node,
                                                const auto& self) -> core::NodeId {
            for (const core::NodeId child_id : node.children) {
                const auto* child = scene.getNodeById(child_id);
                if (!child) {
                    continue;
                }
                if (child->type == core::NodeType::SPLAT || child->type == core::NodeType::POINTCLOUD) {
                    return child->id;
                }
                if (const core::NodeId nested = self(*child, self); nested != core::NULL_NODE) {
                    return nested;
                }
            }
            return core::NULL_NODE;
        };

        const auto resolve = [&scene, &find_child_target](const core::SceneNode* node) -> std::expected<core::NodeId, std::string> {
            if (!node)
                return std::unexpected("Node not found");
            if (node->type == core::NodeType::CROPBOX || node->type == core::NodeType::ELLIPSOID ||
                node->type == core::NodeType::CROP_POLYGON)
                return node->parent_id;
            if (node->type == core::NodeType::SPLAT || node->type == core::NodeType::POINTCLOUD)
                return node->id;
            if (node->type == core::NodeType::DATASET) {
                if (const core::NodeId child_target = find_child_target(*node, find_child_target);
                    child_target != core::NULL_NODE) {
                    return child_target;
                }
            }
            return std::unexpected("Crop boxes can only target splat, pointcloud, or dataset nodes with a model");
        };

        if (requested_node)
            return resolve(scene.getNode(*requested_node));

        const auto selected_name = scene_manager.getSelectedNodeName();
        if (selected_name.empty())
            return std::unexpected("No node specified and no node selected");
        return resolve(scene.getNode(selected_name));
    }

    std::expected<core::NodeId, std::string> resolveCropBoxId(const SceneManager& scene_manager,
                                                              const std::optional<std::string>& requested_node) {
        const auto& scene = scene_manager.getScene();
        if (requested_node) {
            const auto* const node = scene.getNode(*requested_node);
            if (!node)
                return std::unexpected("Node not found: " + *requested_node);

            if (node->type == core::NodeType::CROPBOX && node->cropbox)
                return node->id;

            if (const core::NodeId attached_cropbox = find_attached_child_node(scene, node->id, core::NodeType::CROPBOX);
                attached_cropbox != core::NULL_NODE)
                return attached_cropbox;

            if (node->type == core::NodeType::SPLAT || node->type == core::NodeType::POINTCLOUD) {
                const core::NodeId cropbox_id = scene.getCropBoxForSplat(node->id);
                if (cropbox_id == core::NULL_NODE)
                    return std::unexpected("Node has no crop box: " + *requested_node);
                return cropbox_id;
            }

            return std::unexpected("Node does not reference a crop box: " + *requested_node);
        }

        const core::NodeId cropbox_id = scene_manager.getSelectedNodeCropBoxId();
        if (cropbox_id == core::NULL_NODE)
            return std::unexpected("No crop box specified and no crop box selected");
        return cropbox_id;
    }

    std::expected<core::NodeId, std::string> ensureCropBox(SceneManager& scene_manager,
                                                           RenderingManager* rendering_manager,
                                                           const core::NodeId parent_id,
                                                           const core::CropRole role) {
        auto& scene = scene_manager.getScene();
        const auto* const parent = scene.getNodeById(parent_id);
        if (!parent)
            return std::unexpected("Target node not found");

        if (parent->type != core::NodeType::SPLAT && parent->type != core::NodeType::POINTCLOUD)
            return std::unexpected("Crop boxes can only be attached to splat or pointcloud nodes");

        if (const core::NodeId existing = scene.getCropForRole(parent_id, role, core::NodeType::CROPBOX);
            existing != core::NULL_NODE) {
            remove_opposite_crop_volume_if_present(
                scene_manager, rendering_manager, existing,
                scene.getCropForRole(parent_id, role, core::NodeType::ELLIPSOID), CropVolumeShape::Box);
            remove_opposite_crop_volume_if_present(
                scene_manager, rendering_manager, existing,
                scene.getCropForRole(parent_id, role, core::NodeType::CROP_POLYGON), CropVolumeShape::Box);
            if (rendering_manager) {
                auto settings = rendering_manager->getSettings();
                if (const auto* node = scene.getNodeById(existing)) {
                    settings.show_crop_box = node->visible.get();
                    settings.use_crop_box = node->cropbox ? node->cropbox->enabled : false;
                    settings.show_ellipsoid = false;
                    settings.use_ellipsoid = false;
                }
                rendering_manager->updateSettings(settings);
            }
            return existing;
        }

        if (const core::NodeId existing_ellipsoid = scene.getCropForRole(parent_id, role, core::NodeType::ELLIPSOID);
            existing_ellipsoid != core::NULL_NODE) {
            remove_opposite_crop_volume_if_present(
                scene_manager, rendering_manager, existing_ellipsoid,
                scene.getCropForRole(parent_id, role, core::NodeType::CROP_POLYGON), CropVolumeShape::Ellipsoid);
            return convert_crop_volume_in_place(scene_manager, rendering_manager, existing_ellipsoid, CropVolumeShape::Box);
        }

        if (const auto* const polygon = scene.getNodeById(scene.getCropForRole(parent_id, role, core::NodeType::CROP_POLYGON));
            polygon && polygon->crop_polygon && keeps_node_across_shapes(scene, *polygon))
            return reshape_crop_polygon(scene_manager, rendering_manager, *polygon, CropVolumeShape::Box);

        const auto replaced_polygon = replace_crop_polygon_names(scene, parent_id, role);
        auto history_before = capture_crop_volume_owner(scene_manager, parent_id, replaced_polygon);
        remove_crop_volumes(scene, rendering_manager, replaced_polygon);
        const std::string cropbox_name = crop_volume_name(scene, *parent, role, "_cropbox");
        const core::NodeId cropbox_id = scene.addCropBox(cropbox_name, parent_id, role);
        if (cropbox_id == core::NULL_NODE)
            return std::unexpected("Failed to create crop box for node: " + parent->name);
        const auto* const cropbox_node = scene.getNodeById(cropbox_id);
        const std::string created_cropbox_name = cropbox_node ? cropbox_node->name : cropbox_name;

        core::CropBoxData data;
        if (const auto* current_data = scene.getCropBoxData(cropbox_id)) {
            data = *current_data;
        }
        data.enabled = true;
        scene.setCropBoxData(cropbox_id, data);

        if (cropbox_node) {
            core::events::state::PLYAdded{
                .name = cropbox_node->name,
                .uuid = cropbox_node->uuid,
                .node_gaussians = 0,
                .total_gaussians = scene.getTotalGaussianCount(),
                .is_visible = cropbox_node->visible,
                .parent_name = parent->name,
                .is_group = false,
                .node_type = static_cast<int>(core::NodeType::CROPBOX)}
                .emit();
        }

        if (rendering_manager) {
            auto settings = rendering_manager->getSettings();
            settings.show_crop_box = true;
            settings.use_crop_box = data.enabled;
            settings.show_ellipsoid = false;
            settings.use_ellipsoid = false;
            rendering_manager->updateSettings(settings);
        }

        vis::op::undoHistory().push(std::make_unique<vis::op::SceneGraphPatchEntry>(
            scene_manager,
            "Add Crop Box",
            std::move(history_before),
            capture_crop_volume_owner(scene_manager, parent_id, {created_cropbox_name})));

        return cropbox_id;
    }

    std::expected<void, std::string> updateCropBox(SceneManager& scene_manager,
                                                   RenderingManager* rendering_manager,
                                                   const core::NodeId cropbox_id,
                                                   const CropBoxUpdate& update) {
        auto& scene = scene_manager.getScene();
        const auto* const cropbox_node = scene.getNodeById(cropbox_id);
        if (!cropbox_node || !cropbox_node->cropbox)
            return std::unexpected("Invalid crop box target");

        const auto before_data = *cropbox_node->cropbox;
        const auto before_transform = scene_manager.getNodeTransform(cropbox_node->name);
        bool show_before = cropbox_node->visible;
        bool use_before = cropbox_node->cropbox->enabled;

        auto updated_data = before_data;
        auto updated_components = decomposeTransform(before_transform);

        bool cropbox_changed = false;
        bool transform_changed = false;

        if (update.min_bounds) {
            updated_data.min = *update.min_bounds;
            cropbox_changed = true;
        }
        if (update.max_bounds) {
            updated_data.max = *update.max_bounds;
            cropbox_changed = true;
        }
        if (update.has_inverse) {
            updated_data.inverse = update.inverse;
            cropbox_changed = true;
        }
        if (update.has_enabled) {
            updated_data.enabled = update.enabled;
            cropbox_changed = true;
        }
        if (update.has_use) {
            updated_data.enabled = update.use;
            cropbox_changed = true;
        }
        if (update.translation) {
            updated_components.translation = *update.translation;
            transform_changed = true;
        }
        if (update.rotation) {
            updated_components.rotation = *update.rotation;
            transform_changed = true;
        }
        if (update.scale) {
            updated_components.scale = *update.scale;
            transform_changed = true;
        }

        if (cropbox_changed)
            scene.setCropBoxData(cropbox_id, updated_data);
        if (transform_changed)
            scene_manager.setNodeTransform(cropbox_node->name, composeTransform(updated_components));
        // Crop box data is scene-graph state; a data-only edit must still mark the project modified.
        if (cropbox_changed)
            scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);

        if (rendering_manager && (cropbox_changed || transform_changed))
            rendering_manager->markDirty(vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);

        bool visibility_changed = false;
        if (update.has_show && cropbox_node->visible != update.show) {
            scene_manager.setNodeVisibility(cropbox_id, update.show);
            visibility_changed = true;
        }

        if (rendering_manager && (update.has_show || update.has_use)) {
            auto settings = rendering_manager->getSettings();
            if (update.has_show)
                settings.show_crop_box = update.show;
            if (update.has_use)
                settings.use_crop_box = update.use;
            rendering_manager->updateSettings(settings);
        }

        if (cropbox_changed || transform_changed || visibility_changed) {
            auto entry = std::make_unique<vis::op::CropBoxUndoEntry>(
                scene_manager, rendering_manager, cropbox_node->name, before_data, before_transform,
                show_before, use_before);
            if (entry->hasChanges())
                vis::op::undoHistory().push(std::move(entry));
        }

        return {};
    }

    std::expected<void, std::string> fitCropBoxToParent(SceneManager& scene_manager,
                                                        RenderingManager* rendering_manager,
                                                        const core::NodeId cropbox_id,
                                                        const bool use_percentile) {
        auto& scene = scene_manager.getScene();
        const auto* const cropbox_node = scene.getNodeById(cropbox_id);
        if (!cropbox_node || cropbox_node->type != core::NodeType::CROPBOX || !cropbox_node->cropbox)
            return std::unexpected("Invalid crop box target");

        const auto* const parent = scene.getNodeById(cropbox_node->parent_id);
        if (!parent)
            return std::unexpected("Crop box parent not found");

        glm::vec3 min_bounds, max_bounds;
        bool bounds_valid = false;
        if (parent->type == core::NodeType::SPLAT && parent->model && parent->model->size() > 0) {
            bounds_valid = core::compute_bounds(*parent->model, min_bounds, max_bounds, 0.0f, use_percentile);
        } else if (parent->type == core::NodeType::POINTCLOUD && parent->point_cloud && parent->point_cloud->size() > 0) {
            bounds_valid = core::compute_bounds(*parent->point_cloud, min_bounds, max_bounds, 0.0f, use_percentile);
        }

        if (!bounds_valid)
            return std::unexpected("Cannot compute bounds for node: " + parent->name);

        const auto before_data = *cropbox_node->cropbox;
        const auto before_transform = scene_manager.getNodeTransform(cropbox_node->name);
        bool show_before = cropbox_node->visible;
        bool use_before = cropbox_node->cropbox->enabled;

        const glm::vec3 center = (min_bounds + max_bounds) * 0.5f;
        // A planar cloud has no thickness; a box without one holds none of its points.
        const glm::vec3 half_size = glm::max((max_bounds - min_bounds) * 0.5f, glm::vec3(kCropVolumeMinExtent));

        auto updated_data = before_data;
        updated_data.min = -half_size;
        updated_data.max = half_size;
        scene.setCropBoxData(cropbox_id, updated_data);
        scene.setNodeTransform(cropbox_node->name, glm::translate(glm::mat4(1.0f), center));
        scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);

        if (rendering_manager) {
            auto settings = rendering_manager->getSettings();
            settings.use_crop_box = updated_data.enabled;
            rendering_manager->updateSettings(settings, vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY);
        }

        auto entry = std::make_unique<vis::op::CropBoxUndoEntry>(
            scene_manager, rendering_manager, cropbox_node->name, before_data, before_transform,
            show_before, use_before);
        if (entry->hasChanges())
            vis::op::undoHistory().push(std::move(entry));

        return {};
    }

    std::expected<void, std::string> resetCropBox(SceneManager& scene_manager,
                                                  RenderingManager* rendering_manager,
                                                  const core::NodeId cropbox_id) {
        auto& scene = scene_manager.getScene();
        const auto* const cropbox_node = scene.getNodeById(cropbox_id);
        if (!cropbox_node || cropbox_node->type != core::NodeType::CROPBOX || !cropbox_node->cropbox)
            return std::unexpected("Invalid crop box target");

        const auto before_data = *cropbox_node->cropbox;
        const auto before_transform = scene_manager.getNodeTransform(cropbox_node->name);
        bool show_before = cropbox_node->visible;
        bool use_before = cropbox_node->cropbox->enabled;

        auto reset_data = before_data;
        reset_data.min = glm::vec3(-1.0f);
        reset_data.max = glm::vec3(1.0f);
        reset_data.inverse = false;
        reset_data.enabled = before_data.enabled;
        scene.setCropBoxData(cropbox_id, reset_data);
        scene.setNodeTransform(cropbox_node->name, glm::mat4(1.0f));
        scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);

        if (rendering_manager) {
            auto settings = rendering_manager->getSettings();
            settings.use_crop_box = reset_data.enabled;
            rendering_manager->updateSettings(settings, vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY);
        }

        auto entry = std::make_unique<vis::op::CropBoxUndoEntry>(
            scene_manager, rendering_manager, cropbox_node->name, before_data, before_transform,
            show_before, use_before);
        if (entry->hasChanges())
            vis::op::undoHistory().push(std::move(entry));

        return {};
    }

    std::expected<core::NodeId, std::string> resolveEllipsoidParentId(const SceneManager& scene_manager,
                                                                      const std::optional<std::string>& requested_node) {
        const auto& scene = scene_manager.getScene();
        const auto find_child_target = [&scene](const core::SceneNode& node,
                                                const auto& self) -> core::NodeId {
            for (const core::NodeId child_id : node.children) {
                const auto* child = scene.getNodeById(child_id);
                if (!child) {
                    continue;
                }
                if (child->type == core::NodeType::SPLAT || child->type == core::NodeType::POINTCLOUD) {
                    return child->id;
                }
                if (const core::NodeId nested = self(*child, self); nested != core::NULL_NODE) {
                    return nested;
                }
            }
            return core::NULL_NODE;
        };

        const auto resolve = [&find_child_target](const core::SceneNode* node) -> std::expected<core::NodeId, std::string> {
            if (!node)
                return std::unexpected("Node not found");
            if (node->type == core::NodeType::ELLIPSOID || node->type == core::NodeType::CROPBOX ||
                node->type == core::NodeType::CROP_POLYGON)
                return node->parent_id;
            if (node->type == core::NodeType::SPLAT || node->type == core::NodeType::POINTCLOUD)
                return node->id;
            if (node->type == core::NodeType::DATASET) {
                if (const core::NodeId child_target = find_child_target(*node, find_child_target);
                    child_target != core::NULL_NODE) {
                    return child_target;
                }
            }
            return std::unexpected("Ellipsoids can only target splat, pointcloud, or dataset nodes with a model");
        };

        if (requested_node)
            return resolve(scene.getNode(*requested_node));

        const auto selected_name = scene_manager.getSelectedNodeName();
        if (selected_name.empty())
            return std::unexpected("No node specified and no node selected");
        return resolve(scene.getNode(selected_name));
    }

    std::expected<core::NodeId, std::string> resolveEllipsoidId(const SceneManager& scene_manager,
                                                                const std::optional<std::string>& requested_node) {
        const auto& scene = scene_manager.getScene();
        if (requested_node) {
            const auto* const node = scene.getNode(*requested_node);
            if (!node)
                return std::unexpected("Node not found: " + *requested_node);

            if (node->type == core::NodeType::ELLIPSOID && node->ellipsoid)
                return node->id;

            if (const core::NodeId attached_ellipsoid =
                    find_attached_child_node(scene, node->id, core::NodeType::ELLIPSOID);
                attached_ellipsoid != core::NULL_NODE)
                return attached_ellipsoid;

            if (node->type == core::NodeType::SPLAT || node->type == core::NodeType::POINTCLOUD) {
                const core::NodeId ellipsoid_id = scene.getEllipsoidForSplat(node->id);
                if (ellipsoid_id == core::NULL_NODE)
                    return std::unexpected("Node has no ellipsoid: " + *requested_node);
                return ellipsoid_id;
            }

            return std::unexpected("Node does not reference an ellipsoid: " + *requested_node);
        }

        const core::NodeId ellipsoid_id = scene_manager.getSelectedNodeEllipsoidId();
        if (ellipsoid_id == core::NULL_NODE)
            return std::unexpected("No ellipsoid specified and no ellipsoid selected");
        return ellipsoid_id;
    }

    std::expected<core::NodeId, std::string> ensureEllipsoid(SceneManager& scene_manager,
                                                             RenderingManager* rendering_manager,
                                                             const core::NodeId parent_id,
                                                             const core::CropRole role) {
        constexpr float CIRCUMSCRIBE_FACTOR = 1.732050808f; // sqrt(3)

        auto& scene = scene_manager.getScene();
        const auto* const parent = scene.getNodeById(parent_id);
        if (!parent)
            return std::unexpected("Target node not found");

        if (parent->type != core::NodeType::SPLAT && parent->type != core::NodeType::POINTCLOUD)
            return std::unexpected("Ellipsoids can only be attached to splat or pointcloud nodes");

        if (const core::NodeId existing = scene.getCropForRole(parent_id, role, core::NodeType::ELLIPSOID);
            existing != core::NULL_NODE) {
            remove_opposite_crop_volume_if_present(
                scene_manager, rendering_manager, existing,
                scene.getCropForRole(parent_id, role, core::NodeType::CROPBOX), CropVolumeShape::Ellipsoid);
            remove_opposite_crop_volume_if_present(
                scene_manager, rendering_manager, existing,
                scene.getCropForRole(parent_id, role, core::NodeType::CROP_POLYGON), CropVolumeShape::Ellipsoid);
            if (rendering_manager) {
                auto settings = rendering_manager->getSettings();
                if (const auto* node = scene.getNodeById(existing)) {
                    settings.show_ellipsoid = node->visible.get();
                    settings.use_ellipsoid = node->ellipsoid ? node->ellipsoid->enabled : false;
                    settings.show_crop_box = false;
                    settings.use_crop_box = false;
                }
                rendering_manager->updateSettings(settings);
            }
            return existing;
        }

        // An ellipsoid ROI from an older project stays; a new one would be ignored by training.
        if (rejectsRoiEllipsoid(scene, parent, role))
            return std::unexpected("The training ROI is a box or a polygon; use the Crop for an ellipsoid");

        if (const core::NodeId existing_cropbox = scene.getCropForRole(parent_id, role, core::NodeType::CROPBOX);
            existing_cropbox != core::NULL_NODE) {
            remove_opposite_crop_volume_if_present(
                scene_manager, rendering_manager, existing_cropbox,
                scene.getCropForRole(parent_id, role, core::NodeType::CROP_POLYGON), CropVolumeShape::Box);
            return convert_crop_volume_in_place(scene_manager, rendering_manager, existing_cropbox, CropVolumeShape::Ellipsoid);
        }

        if (const auto* const polygon = scene.getNodeById(scene.getCropForRole(parent_id, role, core::NodeType::CROP_POLYGON));
            polygon && polygon->crop_polygon && keeps_node_across_shapes(scene, *polygon))
            return reshape_crop_polygon(scene_manager, rendering_manager, *polygon, CropVolumeShape::Ellipsoid);

        const auto replaced_polygon = replace_crop_polygon_names(scene, parent_id, role);
        auto history_before = capture_crop_volume_owner(scene_manager, parent_id, replaced_polygon);
        remove_crop_volumes(scene, rendering_manager, replaced_polygon);
        const std::string ellipsoid_name = crop_volume_name(scene, *parent, role, "_ellipsoid");
        const core::NodeId ellipsoid_id = scene.addEllipsoid(ellipsoid_name, parent_id, role);
        if (ellipsoid_id == core::NULL_NODE)
            return std::unexpected("Failed to create ellipsoid for node: " + parent->name);
        const auto* const ellipsoid_node = scene.getNodeById(ellipsoid_id);
        const std::string created_ellipsoid_name = ellipsoid_node ? ellipsoid_node->name : ellipsoid_name;

        core::EllipsoidData data;
        glm::vec3 min_bounds, max_bounds;
        if (scene.getNodeBounds(parent_id, min_bounds, max_bounds)) {
            const glm::vec3 center = (min_bounds + max_bounds) * 0.5f;
            const glm::vec3 half_size = (max_bounds - min_bounds) * 0.5f;
            data.radii = half_size * CIRCUMSCRIBE_FACTOR;
            data.radii = glm::mix(data.radii, glm::vec3(kCropVolumeMinExtent),
                                  glm::lessThanEqual(data.radii, glm::vec3(0.0f)));
            scene.setNodeTransform(created_ellipsoid_name, glm::translate(glm::mat4(1.0f), center));
        }
        data.enabled = true;
        scene.setEllipsoidData(ellipsoid_id, data);

        if (ellipsoid_node) {
            core::events::state::PLYAdded{
                .name = ellipsoid_node->name,
                .uuid = ellipsoid_node->uuid,
                .node_gaussians = 0,
                .total_gaussians = scene.getTotalGaussianCount(),
                .is_visible = ellipsoid_node->visible,
                .parent_name = parent->name,
                .is_group = false,
                .node_type = static_cast<int>(core::NodeType::ELLIPSOID)}
                .emit();
        }

        if (rendering_manager) {
            auto settings = rendering_manager->getSettings();
            settings.show_ellipsoid = true;
            settings.use_ellipsoid = data.enabled;
            settings.show_crop_box = false;
            settings.use_crop_box = false;
            rendering_manager->updateSettings(settings);
        }

        // Announce the new volume again now that its radii and transform are set.
        scene.notifyMutation(core::Scene::MutationType::NODE_ADDED);
        vis::op::undoHistory().push(std::make_unique<vis::op::SceneGraphPatchEntry>(
            scene_manager,
            "Add Ellipsoid",
            std::move(history_before),
            capture_crop_volume_owner(scene_manager, parent_id, {created_ellipsoid_name})));
        return ellipsoid_id;
    }

    std::expected<void, std::string> updateEllipsoid(SceneManager& scene_manager,
                                                     RenderingManager* rendering_manager,
                                                     const core::NodeId ellipsoid_id,
                                                     const EllipsoidUpdate& update) {
        auto& scene = scene_manager.getScene();
        const auto* const ellipsoid_node = scene.getNodeById(ellipsoid_id);
        if (!ellipsoid_node || !ellipsoid_node->ellipsoid)
            return std::unexpected("Invalid ellipsoid target");

        const auto before_data = *ellipsoid_node->ellipsoid;
        const auto before_transform = scene_manager.getNodeTransform(ellipsoid_node->name);
        bool show_before = ellipsoid_node->visible;
        bool use_before = ellipsoid_node->ellipsoid->enabled;

        auto updated_data = before_data;
        auto updated_components = decomposeTransform(before_transform);

        bool ellipsoid_changed = false;
        bool transform_changed = false;

        if (update.radii) {
            updated_data.radii = glm::max(*update.radii, glm::vec3(1e-4f));
            ellipsoid_changed = true;
        }
        if (update.has_inverse) {
            updated_data.inverse = update.inverse;
            ellipsoid_changed = true;
        }
        if (update.has_enabled) {
            updated_data.enabled = update.enabled;
            ellipsoid_changed = true;
        }
        if (update.has_use) {
            updated_data.enabled = update.use;
            ellipsoid_changed = true;
        }
        if (update.translation) {
            updated_components.translation = *update.translation;
            transform_changed = true;
        }
        if (update.rotation) {
            updated_components.rotation = *update.rotation;
            transform_changed = true;
        }
        if (update.scale) {
            updated_components.scale = *update.scale;
            transform_changed = true;
        }

        if (ellipsoid_changed)
            scene.setEllipsoidData(ellipsoid_id, updated_data);
        if (transform_changed)
            scene_manager.setNodeTransform(ellipsoid_node->name, composeTransform(updated_components));

        if (rendering_manager && (ellipsoid_changed || transform_changed))
            rendering_manager->markDirty(vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);

        bool visibility_changed = false;
        if (update.has_show && ellipsoid_node->visible != update.show) {
            scene_manager.setNodeVisibility(ellipsoid_id, update.show);
            visibility_changed = true;
        }

        if (rendering_manager && (update.has_show || update.has_use)) {
            auto settings = rendering_manager->getSettings();
            if (update.has_show)
                settings.show_ellipsoid = update.show;
            if (update.has_use)
                settings.use_ellipsoid = update.use;
            rendering_manager->updateSettings(settings);
        }

        if (ellipsoid_changed)
            scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);

        if (ellipsoid_changed || transform_changed || visibility_changed) {
            auto entry = std::make_unique<vis::op::EllipsoidUndoEntry>(
                scene_manager, rendering_manager, ellipsoid_node->name, before_data, before_transform,
                show_before, use_before);
            if (entry->hasChanges())
                vis::op::undoHistory().push(std::move(entry));
        }

        return {};
    }

    std::expected<void, std::string> fitEllipsoidToParent(SceneManager& scene_manager,
                                                          RenderingManager* rendering_manager,
                                                          const core::NodeId ellipsoid_id,
                                                          const bool use_percentile) {
        constexpr float CIRCUMSCRIBE_FACTOR = 1.732050808f; // sqrt(3)

        auto& scene = scene_manager.getScene();
        const auto* const ellipsoid_node = scene.getNodeById(ellipsoid_id);
        if (!ellipsoid_node || ellipsoid_node->type != core::NodeType::ELLIPSOID || !ellipsoid_node->ellipsoid)
            return std::unexpected("Invalid ellipsoid target");

        const auto* const parent = scene.getNodeById(ellipsoid_node->parent_id);
        if (!parent)
            return std::unexpected("Ellipsoid parent not found");

        glm::vec3 min_bounds, max_bounds;
        bool bounds_valid = false;
        if (parent->type == core::NodeType::SPLAT && parent->model && parent->model->size() > 0) {
            bounds_valid = core::compute_bounds(*parent->model, min_bounds, max_bounds, 0.0f, use_percentile);
        } else if (parent->type == core::NodeType::POINTCLOUD && parent->point_cloud && parent->point_cloud->size() > 0) {
            bounds_valid = core::compute_bounds(*parent->point_cloud, min_bounds, max_bounds, 0.0f, use_percentile);
        }

        if (!bounds_valid)
            return std::unexpected("Cannot compute bounds for node: " + parent->name);

        const auto before_data = *ellipsoid_node->ellipsoid;
        const auto before_transform = scene_manager.getNodeTransform(ellipsoid_node->name);
        bool show_before = ellipsoid_node->visible;
        bool use_before = ellipsoid_node->ellipsoid->enabled;

        auto updated_data = before_data;
        updated_data.radii = glm::max((max_bounds - min_bounds) * 0.5f * CIRCUMSCRIBE_FACTOR, glm::vec3(1e-4f));
        scene.setEllipsoidData(ellipsoid_id, updated_data);
        scene_manager.setNodeTransform(
            ellipsoid_node->name,
            glm::translate(glm::mat4(1.0f), (min_bounds + max_bounds) * 0.5f));

        if (rendering_manager) {
            auto settings = rendering_manager->getSettings();
            settings.use_ellipsoid = updated_data.enabled;
            rendering_manager->updateSettings(settings, vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY);
        }

        scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);

        auto entry = std::make_unique<vis::op::EllipsoidUndoEntry>(
            scene_manager, rendering_manager, ellipsoid_node->name, before_data, before_transform,
            show_before, use_before);
        if (entry->hasChanges())
            vis::op::undoHistory().push(std::move(entry));

        return {};
    }

    std::expected<void, std::string> resetEllipsoid(SceneManager& scene_manager,
                                                    RenderingManager* rendering_manager,
                                                    const core::NodeId ellipsoid_id) {
        auto& scene = scene_manager.getScene();
        const auto* const ellipsoid_node = scene.getNodeById(ellipsoid_id);
        if (!ellipsoid_node || ellipsoid_node->type != core::NodeType::ELLIPSOID || !ellipsoid_node->ellipsoid)
            return std::unexpected("Invalid ellipsoid target");

        const auto before_data = *ellipsoid_node->ellipsoid;
        const auto before_transform = scene_manager.getNodeTransform(ellipsoid_node->name);
        bool show_before = ellipsoid_node->visible;
        bool use_before = ellipsoid_node->ellipsoid->enabled;

        auto reset_data = before_data;
        reset_data.radii = glm::vec3(1.0f);
        reset_data.inverse = false;
        reset_data.enabled = before_data.enabled;
        scene.setEllipsoidData(ellipsoid_id, reset_data);
        scene_manager.setNodeTransform(ellipsoid_node->name, glm::mat4(1.0f));

        if (rendering_manager) {
            auto settings = rendering_manager->getSettings();
            settings.use_ellipsoid = reset_data.enabled;
            rendering_manager->updateSettings(settings, vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY);
        }

        scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);

        auto entry = std::make_unique<vis::op::EllipsoidUndoEntry>(
            scene_manager, rendering_manager, ellipsoid_node->name, before_data, before_transform,
            show_before, use_before);
        if (entry->hasChanges())
            vis::op::undoHistory().push(std::move(entry));

        return {};
    }

    lfs::Result<void> fitCropPolygonToParent(SceneManager& scene_manager,
                                             RenderingManager* rendering_manager,
                                             const core::NodeId polygon_id,
                                             const bool use_percentile) {
        auto& scene = scene_manager.getScene();
        const auto* const polygon_node = find_crop_polygon(scene, polygon_id);
        if (!polygon_node)
            return crop_polygon_failure(lfs::ErrorCode::InvalidArgument, "Invalid crop polygon target");

        const auto* const parent = scene.getNodeById(polygon_node->parent_id);
        if (!parent)
            return crop_polygon_failure(lfs::ErrorCode::NotFound, "Crop polygon parent not found");

        glm::vec3 min_bounds, max_bounds;
        bool bounds_valid = false;
        if (parent->type == core::NodeType::SPLAT && parent->model && parent->model->size() > 0) {
            bounds_valid = core::compute_bounds(*parent->model, min_bounds, max_bounds, 0.0f, use_percentile);
        } else if (parent->type == core::NodeType::POINTCLOUD && parent->point_cloud && parent->point_cloud->size() > 0) {
            bounds_valid = core::compute_bounds(*parent->point_cloud, min_bounds, max_bounds, 0.0f, use_percentile);
        }
        if (!bounds_valid)
            return crop_polygon_failure(lfs::ErrorCode::FailedPrecondition, "Cannot compute bounds for node: " + parent->name);

        const auto frame = unscaled_crop_polygon_frame(scene_manager.getNodeTransform(polygon_node->name));
        if (!frame)
            return crop_polygon_failure(lfs::ErrorCode::InvalidArgument, "The crop polygon transform is singular");

        // The parent's bounds corners seen from the unscaled polygon frame; their box is the new prism box.
        const glm::mat4 frame_from_parent = glm::inverse(*frame);
        glm::vec3 lo(std::numeric_limits<float>::max());
        glm::vec3 hi(std::numeric_limits<float>::lowest());
        for (int corner = 0; corner < 8; ++corner) {
            const glm::vec3 point((corner & 1) ? max_bounds.x : min_bounds.x,
                                  (corner & 2) ? max_bounds.y : min_bounds.y,
                                  (corner & 4) ? max_bounds.z : min_bounds.z);
            const glm::vec3 local(frame_from_parent * glm::vec4(point, 1.0f));
            lo = glm::min(lo, local);
            hi = glm::max(hi, local);
        }

        const auto& polygon = *polygon_node->crop_polygon;
        const glm::vec3 prism_half_extents(core::crop_polygon::outlineHalfExtents(polygon.vertices), polygon.half_depth);
        const glm::vec3 fitted_half_extents =
            glm::max((hi - lo) * 0.5f, glm::vec3(core::crop_polygon::kMinHalfDepth));
        glm::mat4 fitted = *frame;
        fitted[3] = *frame * glm::vec4((lo + hi) * 0.5f, 1.0f);
        for (int axis = 0; axis < 3; ++axis)
            fitted[axis] *= fitted_half_extents[axis] / prism_half_extents[axis];
        return commit_crop_polygon_edit(scene_manager, rendering_manager, *polygon_node, polygon, fitted);
    }

    lfs::Result<void> resetCropPolygon(SceneManager& scene_manager,
                                       RenderingManager* rendering_manager,
                                       const core::NodeId polygon_id) {
        const auto* const polygon_node = find_crop_polygon(scene_manager.getScene(), polygon_id);
        if (!polygon_node)
            return crop_polygon_failure(lfs::ErrorCode::InvalidArgument, "Invalid crop polygon target");

        const auto frame = unscaled_crop_polygon_frame(scene_manager.getNodeTransform(polygon_node->name));
        if (!frame)
            return crop_polygon_failure(lfs::ErrorCode::InvalidArgument, "The crop polygon transform is singular");
        return commit_crop_polygon_edit(scene_manager, rendering_manager, *polygon_node, *polygon_node->crop_polygon,
                                        *frame);
    }

    lfs::Result<void> setCropPolygonOutline(SceneManager& scene_manager,
                                            RenderingManager* rendering_manager,
                                            const core::NodeId polygon_id,
                                            std::vector<glm::vec2> vertices) {
        const auto* const polygon_node = find_crop_polygon(scene_manager.getScene(), polygon_id);
        if (!polygon_node)
            return crop_polygon_failure(lfs::ErrorCode::InvalidArgument, "Invalid crop polygon target");

        // Scene::setCropPolygonData rejects an invalid outline before anything changes.
        glm::vec2 lo(std::numeric_limits<float>::max());
        glm::vec2 hi(std::numeric_limits<float>::lowest());
        for (const glm::vec2& vertex : vertices) {
            lo = glm::min(lo, vertex);
            hi = glm::max(hi, vertex);
        }
        const glm::vec2 centre = (lo + hi) * 0.5f;
        for (glm::vec2& vertex : vertices)
            vertex -= centre;

        auto data = *polygon_node->crop_polygon;
        data.vertices = std::move(vertices);
        const glm::mat4 transform =
            glm::translate(scene_manager.getNodeTransform(polygon_node->name), glm::vec3(centre, 0.0f));
        return commit_crop_polygon_edit(scene_manager, rendering_manager, *polygon_node, data, transform);
    }

    lfs::Result<core::NodeId> createCropPolygon(SceneManager& scene_manager,
                                                RenderingManager* rendering_manager,
                                                const core::NodeId parent_id,
                                                core::CropPolygonData data,
                                                const glm::mat4& local_transform) {
        auto& scene = scene_manager.getScene();
        const auto* const parent = scene.getNodeById(parent_id);
        if (!parent)
            return crop_polygon_error(lfs::ErrorCode::NotFound, "Target node not found");
        if (parent->type != core::NodeType::SPLAT && parent->type != core::NodeType::POINTCLOUD)
            return crop_polygon_error(lfs::ErrorCode::InvalidArgument,
                                      "Crop polygons can only be attached to splat or point cloud nodes");
        if (!core::crop_polygon::isValidOutline(data.vertices) ||
            !core::crop_polygon::isValidHalfDepth(data.half_depth))
            return crop_polygon_error(lfs::ErrorCode::InvalidArgument,
                                      "The crop polygon outline or depth is degenerate");

        // Only the volume of the same role is replaced; a point cloud's ROI and Crop are independent.
        std::vector<const core::SceneNode*> same_role;
        for (const core::NodeId volume_id : {scene.getCropForRole(parent_id, data.role, core::NodeType::CROPBOX),
                                             scene.getCropForRole(parent_id, data.role, core::NodeType::ELLIPSOID),
                                             scene.getCropForRole(parent_id, data.role, core::NodeType::CROP_POLYGON)}) {
            if (const auto* const volume = scene.getNodeById(volume_id))
                same_role.push_back(volume);
        }
        if (same_role.size() == 1 && keeps_node_across_shapes(scene, *same_role.front())) {
            data.enabled = true;
            return reshape_crop_volume(scene_manager, rendering_manager, same_role.front()->id, nullptr, nullptr,
                                       std::make_unique<core::CropPolygonData>(std::move(data)), local_transform,
                                       "Add Crop Polygon");
        }
        std::vector<std::string> replaced;
        for (const auto* const volume : same_role)
            replaced.push_back(volume->name);

        auto history_before = capture_crop_volume_owner(scene_manager, parent_id, replaced);
        remove_crop_volumes(scene, rendering_manager, replaced);

        const std::string parent_name = parent->name;
        const std::string polygon_name_base = crop_volume_name(scene, *parent, data.role, "_crop_polygon");
        data.enabled = true;
        const core::NodeId polygon_id =
            scene.addCropPolygon(polygon_name_base, parent_id, std::move(data), local_transform);
        const auto* const polygon_node = scene.getNodeById(polygon_id);
        if (!polygon_node)
            return crop_polygon_error(lfs::ErrorCode::Internal, "Failed to create crop polygon for node: " + parent_name);
        const std::string polygon_name = polygon_node->name;

        core::events::state::PLYAdded{
            .name = polygon_name,
            .uuid = polygon_node->uuid,
            .node_gaussians = 0,
            .total_gaussians = scene.getTotalGaussianCount(),
            .is_visible = polygon_node->visible,
            .parent_name = parent_name,
            .is_group = false,
            .node_type = static_cast<int>(core::NodeType::CROP_POLYGON)}
            .emit();

        if (rendering_manager)
            rendering_manager->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);

        vis::op::undoHistory().push(std::make_unique<vis::op::SceneGraphPatchEntry>(
            scene_manager,
            "Add Crop Polygon",
            std::move(history_before),
            capture_crop_volume_owner(scene_manager, parent_id, {polygon_name})));
        return polygon_id;
    }

    lfs::Result<core::NodeId> resolveCropPolygonId(const SceneManager& scene_manager,
                                                   const std::optional<std::string>& requested_node) {
        const auto& scene = scene_manager.getScene();
        if (!requested_node) {
            const core::NodeId polygon_id = scene_manager.getSelectedNodeCropPolygonId();
            if (polygon_id == core::NULL_NODE)
                return crop_polygon_error(lfs::ErrorCode::NotFound,
                                          "No crop polygon specified and no crop polygon selected");
            return polygon_id;
        }

        const auto* const node = scene.getNode(*requested_node);
        if (!node)
            return crop_polygon_error(lfs::ErrorCode::NotFound, "Node not found: " + *requested_node);
        if (node->type == core::NodeType::CROP_POLYGON && node->crop_polygon)
            return node->id;
        if (const core::NodeId polygon_id = scene.getCropPolygonForSplat(node->id); polygon_id != core::NULL_NODE)
            return polygon_id;
        return crop_polygon_error(lfs::ErrorCode::NotFound, "Node has no crop polygon: " + *requested_node);
    }

    lfs::Status updateCropPolygon(SceneManager& scene_manager,
                                  RenderingManager* rendering_manager,
                                  const core::NodeId polygon_id,
                                  const CropPolygonUpdate& update) {
        auto& scene = scene_manager.getScene();
        const auto* const polygon_node = scene.getNodeById(polygon_id);
        if (!polygon_node || polygon_node->type != core::NodeType::CROP_POLYGON || !polygon_node->crop_polygon)
            return lfs::Status::failure(crop_polygon_error(lfs::ErrorCode::NotFound, "Invalid crop polygon target"));

        const auto before = *polygon_node->crop_polygon;
        auto updated = before;
        if (update.half_depth)
            updated.half_depth = *update.half_depth;
        if (update.has_inverse)
            updated.inverse = update.inverse;
        if (update.has_enabled)
            updated.enabled = update.enabled;
        if (!core::crop_polygon::isValidHalfDepth(updated.half_depth))
            return lfs::Status::failure(crop_polygon_error(lfs::ErrorCode::InvalidArgument,
                                                           "Crop polygon half depth must be positive and finite"));

        const std::string name = polygon_node->name;
        const glm::mat4 transform = scene_manager.getNodeTransform(name);
        const bool show = polygon_node->visible;
        if (!scene.setCropPolygonData(polygon_id, updated))
            return lfs::Status::failure(crop_polygon_error(lfs::ErrorCode::InvalidArgument, "Invalid crop polygon data"));
        // Crop polygon data is scene-graph state; a data-only edit must still mark the project modified.
        scene.notifyMutation(core::Scene::MutationType::TRANSFORM_CHANGED);
        if (rendering_manager)
            rendering_manager->markDirty(vis::DirtyFlag::SPLATS | vis::DirtyFlag::OVERLAY,
                                         lfs::vis::FrameReason::SceneChange);

        auto entry = std::make_unique<vis::op::CropPolygonUndoEntry>(scene_manager, name, before, transform, show);
        if (entry->hasChanges())
            vis::op::undoHistory().push(std::move(entry));
        return {};
    }

} // namespace lfs::vis::cap
