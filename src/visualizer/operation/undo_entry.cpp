/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "undo_entry.hpp"
#include "core/collision.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "gui/gui_manager.hpp"
#include "io/loaders/loader_utils.hpp"
#include "python/python_runtime.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/vulkan_external_tensor.hpp"
#include "scene/scene_manager.hpp"
#include "training/training_setup.hpp"
#include "undo_history.hpp"
#include "visualizer_impl.hpp"
#include <algorithm>
#include <array>
#include <cuda_runtime.h>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_set>

namespace lfs::vis::op {

    namespace {
        using lfs::core::events::state::NodeReparented;
        using lfs::core::events::state::PLYAdded;
        using lfs::core::events::state::PLYRemoved;
        using lfs::core::events::state::SceneCleared;
        constexpr auto PROPERTY_COALESCE_WINDOW = std::chrono::milliseconds(500);
        constexpr size_t DENSE_SELECTION_SNAPSHOT_THRESHOLD = 1u << 20;

        bool cropBoxesEqual(const lfs::core::CropBoxData& lhs, const lfs::core::CropBoxData& rhs) {
            return lhs.min == rhs.min &&
                   lhs.max == rhs.max &&
                   lhs.inverse == rhs.inverse &&
                   lhs.enabled == rhs.enabled &&
                   lhs.color == rhs.color &&
                   lhs.line_width == rhs.line_width &&
                   lhs.flash_intensity == rhs.flash_intensity &&
                   lhs.role == rhs.role;
        }

        bool ellipsoidsEqual(const lfs::core::EllipsoidData& lhs, const lfs::core::EllipsoidData& rhs) {
            return lhs.radii == rhs.radii &&
                   lhs.inverse == rhs.inverse &&
                   lhs.enabled == rhs.enabled &&
                   lhs.color == rhs.color &&
                   lhs.line_width == rhs.line_width &&
                   lhs.flash_intensity == rhs.flash_intensity &&
                   lhs.role == rhs.role;
        }

        bool cropPolygonsEqual(const lfs::core::CropPolygonData& lhs, const lfs::core::CropPolygonData& rhs) {
            return lhs.vertices == rhs.vertices &&
                   lhs.half_depth == rhs.half_depth &&
                   lhs.inverse == rhs.inverse &&
                   lhs.enabled == rhs.enabled &&
                   lhs.color == rhs.color &&
                   lhs.line_width == rhs.line_width &&
                   lhs.flash_intensity == rhs.flash_intensity &&
                   lhs.role == rhs.role;
        }

        std::string propertyUndoLabel(const std::string& property_path) {
            if (property_path.ends_with(".transform")) {
                return "Set Transform";
            }
            if (property_path.ends_with(".visible")) {
                return "Set Visibility";
            }
            if (property_path.ends_with(".locked")) {
                return "Set Lock State";
            }
            return "Set Property";
        }

        std::string propertyUndoScope(const std::string& property_path) {
            if (property_path.contains("scene_node")) {
                return "scene_graph";
            }
            if (property_path.contains("crop_box")) {
                return "cropbox";
            }
            if (property_path.contains("ellipsoid")) {
                return "ellipsoid";
            }
            if (property_path.contains("crop_polygon")) {
                return "crop_polygon";
            }
            return "property";
        }

        size_t estimateAnyBytes(const std::any& value) {
            if (!value.has_value()) {
                return 0;
            }
            if (value.type() == typeid(bool)) {
                return sizeof(bool);
            }
            if (value.type() == typeid(int)) {
                return sizeof(int);
            }
            if (value.type() == typeid(size_t)) {
                return sizeof(size_t);
            }
            if (value.type() == typeid(float)) {
                return sizeof(float);
            }
            if (value.type() == typeid(double)) {
                return sizeof(double);
            }
            if (value.type() == typeid(glm::vec2)) {
                return sizeof(glm::vec2);
            }
            if (value.type() == typeid(glm::vec3)) {
                return sizeof(glm::vec3);
            }
            if (value.type() == typeid(glm::vec4)) {
                return sizeof(glm::vec4);
            }
            if (value.type() == typeid(glm::mat4)) {
                return sizeof(glm::mat4);
            }
            if (value.type() == typeid(std::string)) {
                return std::any_cast<const std::string&>(value).size();
            }
            if (value.type() == typeid(std::filesystem::path)) {
                return std::any_cast<const std::filesystem::path&>(value).native().size();
            }
            return sizeof(std::any);
        }

        DirtyMask propertyDirtyFlags(const std::string& property_path) {
            if (property_path.ends_with(".transform")) {
                return DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY;
            }
            if (property_path.ends_with(".visible")) {
                return DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY;
            }
            if (property_path.ends_with(".locked")) {
                return DirtyFlag::OVERLAY;
            }
            if (property_path.contains("crop_box") || property_path.contains("ellipsoid") ||
                property_path.contains("crop_polygon")) {
                return DirtyFlag::SPLATS | DirtyFlag::OVERLAY;
            }
            if (property_path.contains("scene_node")) {
                return DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY;
            }
            return DirtyFlag::ALL;
        }

        std::string snapshotScope(const ModifiesFlag captured) {
            const bool selection = hasFlag(captured, ModifiesFlag::SELECTION);
            const bool transforms = hasFlag(captured, ModifiesFlag::TRANSFORMS);
            const bool topology = hasFlag(captured, ModifiesFlag::TOPOLOGY);
            if (selection && !transforms && !topology) {
                return "selection";
            }
            if (transforms && !selection && !topology) {
                return "transform";
            }
            if (topology && !selection && !transforms) {
                return "topology";
            }
            if (selection || transforms || topology) {
                return "scene";
            }
            return "general";
        }

        DirtyMask snapshotDirtyFlags(const ModifiesFlag captured) {
            DirtyMask flags = 0;
            if (hasFlag(captured, ModifiesFlag::SELECTION)) {
                flags |= DirtyFlag::SELECTION;
            }
            if (hasFlag(captured, ModifiesFlag::TRANSFORMS)) {
                flags |= DirtyFlag::MESH | DirtyFlag::OVERLAY;
            }
            if (hasFlag(captured, ModifiesFlag::TOPOLOGY)) {
                flags |= DirtyFlag::SPLATS | DirtyFlag::SELECTION;
            }
            return flags == 0 ? DirtyFlag::ALL : flags;
        }

        DirtyMask sceneGraphMetadataDirtyFlags() {
            return DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY | DirtyFlag::SELECTION;
        }

        SceneGraphNodeMetadataSnapshot captureNodeMetadataSnapshot(const SceneManager& scene_manager,
                                                                   const lfs::core::SceneNode& node);

        void restorePlyPathForSnapshot(SceneManager& scene_manager,
                                       const lfs::core::Uuid& node_uuid,
                                       const std::optional<std::filesystem::path>& source_path) {
            if (source_path) {
                scene_manager.setPlyPath(node_uuid, *source_path);
            } else {
                scene_manager.clearPlyPath(node_uuid);
            }
        }

        void clearPlyPathsForSubtree(SceneManager& scene_manager, const lfs::core::NodeId root_id) {
            const auto* node = scene_manager.getScene().getNodeById(root_id);
            if (!node) {
                return;
            }

            const auto children = node->children;
            for (const lfs::core::NodeId child_id : children) {
                clearPlyPathsForSubtree(scene_manager, child_id);
            }
            scene_manager.clearPlyPath(node->uuid);
        }

        [[nodiscard]] std::string resolveExistingNodeName(
            const lfs::core::Scene& scene,
            const lfs::core::Uuid& uuid) {
            if (uuid.is_nil()) {
                return {};
            }
            const auto* node = scene.getNodeByUuid(uuid);
            return node ? node->name : std::string{};
        }

        void applyNodeMetadataSnapshotUnchecked(SceneManager& scene_manager,
                                                const SceneGraphNodeMetadataSnapshot& target,
                                                std::string current_name,
                                                const int current_order_index,
                                                const bool emit_reparent_event) {
            auto& scene = scene_manager.getScene();

            auto* node = scene.getMutableNode(current_name);
            if (!node) {
                throw std::runtime_error("Cannot restore scene node metadata for '" + target.name + "'");
            }
            if (!target.uuid.is_nil() && node->uuid != target.uuid) {
                throw std::runtime_error("Scene node UUID mismatch while restoring metadata for '" + target.name + "'");
            }

            if (current_name != target.name) {
                if (!scene.renameNode(current_name, target.name)) {
                    throw std::runtime_error("Failed to rename node '" + current_name + "' to '" + target.name + "'");
                }
                current_name = target.name;
                node = scene.getMutableNode(current_name);
                if (!node) {
                    throw std::runtime_error("Renamed node not found: '" + current_name + "'");
                }
            }

            lfs::core::NodeId desired_parent = lfs::core::NULL_NODE;
            if (!target.parent_uuid.is_nil()) {
                desired_parent = scene.getNodeIdByUuid(target.parent_uuid);
                if (desired_parent == lfs::core::NULL_NODE) {
                    throw std::runtime_error("Missing parent UUID " + target.parent_uuid.to_string() +
                                             " for node '" + target.name + "'");
                }
            }

            const bool parent_differs = (node->parent_id != desired_parent);
            if (parent_differs || target.order_index >= 0) {
                std::string old_parent_name;
                if (node->parent_id != lfs::core::NULL_NODE) {
                    if (const auto* old_parent = scene.getNodeById(node->parent_id)) {
                        old_parent_name = old_parent->name;
                    }
                }

                // History stores the final slot; moveNode accepts a slot before self-removal.
                int insertion_index = target.order_index;
                if (!parent_differs && current_order_index >= 0 && insertion_index > current_order_index)
                    ++insertion_index;
                // moveNode also returns false when the node is already at the target slot.
                (void)scene.moveNode(node->id, desired_parent, insertion_index);
                node = scene.getMutableNode(current_name);
                if (!node || node->parent_id != desired_parent) {
                    throw std::runtime_error("Failed to reparent node '" + current_name + "'");
                }

                if (parent_differs) {
                    scene_manager.invalidateNodeSelectionMask();
                    if (emit_reparent_event) {
                        NodeReparented{
                            .name = target.name,
                            .old_parent = old_parent_name,
                            .new_parent = target.parent_name,
                            .from_history = true}
                            .emit();
                    }
                }
            }

            scene.setNodeTransform(current_name, target.local_transform);
            node->visible.set(target.visible, false);
            node->locked.set(target.locked, false);
            if (node->type == lfs::core::NodeType::CAMERA) {
                if (node->training_enabled != target.training_enabled)
                    scene.setCameraTrainingEnabled(node->id, target.training_enabled);
            } else {
                node->training_enabled = target.training_enabled;
            }
            node->payload_diverged = target.payload_diverged;
            node->point_cloud_source = target.point_cloud_source;
            restorePlyPathForSnapshot(scene_manager, target.uuid, target.source_path);
        }

        void applyNodeMetadataSnapshot(SceneManager& scene_manager,
                                       const SceneGraphNodeMetadataSnapshot& target,
                                       const bool emit_reparent_event) {
            auto& scene = scene_manager.getScene();
            const std::string current_name = resolveExistingNodeName(scene, target.uuid);
            if (current_name.empty()) {
                throw std::runtime_error("Cannot restore scene node metadata for '" + target.name + "'");
            }

            const auto* current_node = scene.getNode(current_name);
            if (!current_node) {
                throw std::runtime_error("Cannot restore scene node metadata for '" + target.name + "'");
            }
            const auto before = captureNodeMetadataSnapshot(scene_manager, *current_node);

            try {
                applyNodeMetadataSnapshotUnchecked(scene_manager, target, current_name, before.order_index, emit_reparent_event);
            } catch (const HistoryCorruptionError&) {
                throw;
            } catch (...) {
                try {
                    const auto rollback_name = resolveExistingNodeName(scene, before.uuid);
                    if (rollback_name.empty()) {
                        throw std::runtime_error("Rollback target node missing");
                    }
                    const auto rollback_state = captureNodeMetadataSnapshot(scene_manager, *scene.getNode(rollback_name));
                    applyNodeMetadataSnapshotUnchecked(scene_manager, before, rollback_name, rollback_state.order_index, false);
                } catch (const std::exception& rollback_error) {
                    throw HistoryCorruptionError(
                        "Failed to rollback scene node metadata for '" + target.name + "': " +
                        std::string(rollback_error.what()));
                } catch (...) {
                    throw HistoryCorruptionError(
                        "Failed to rollback scene node metadata for '" + target.name + "': unknown exception");
                }
                throw;
            }
        }

        size_t tensorBytes(const lfs::core::Tensor& tensor) {
            return tensor.is_valid() ? tensor.bytes() : 0;
        }

        UndoMemoryBreakdown tensorMemory(const lfs::core::Tensor& tensor) {
            if (!tensor.is_valid()) {
                return {};
            }
            if (tensor.device() == lfs::core::Device::CUDA) {
                return UndoMemoryBreakdown{
                    .cpu_bytes = 0,
                    .gpu_bytes = tensor.bytes(),
                };
            }
            return UndoMemoryBreakdown{
                .cpu_bytes = tensor.bytes(),
                .gpu_bytes = 0,
            };
        }

        void offloadTensor(lfs::core::Tensor& tensor) {
            if (tensor.is_valid() && tensor.device() != lfs::core::Device::CPU) {
                tensor = tensor.to(lfs::core::Device::CPU).contiguous();
            }
        }

        void restoreTensorToDevice(lfs::core::Tensor& tensor, const lfs::core::Device device) {
            if (tensor.is_valid() && tensor.device() != device) {
                tensor = tensor.to(device).contiguous();
            }
        }

        bool selectionGroupsEqual(const std::vector<lfs::core::SelectionGroup>& lhs,
                                  const std::vector<lfs::core::SelectionGroup>& rhs) {
            if (lhs.size() != rhs.size())
                return false;
            for (size_t i = 0; i < lhs.size(); ++i) {
                const auto& a = lhs[i];
                const auto& b = rhs[i];
                if (a.id != b.id || a.name != b.name || a.color != b.color || a.count != b.count ||
                    a.locked != b.locked) {
                    return false;
                }
            }
            return true;
        }

        bool selectionMetadataEqual(const lfs::core::Scene::SelectionStateSnapshot& lhs,
                                    const lfs::core::Scene::SelectionStateMetadata& rhs) {
            return lhs.has_selection == rhs.has_selection &&
                   lhs.active_group_id == rhs.active_group_id &&
                   lhs.next_group_id == rhs.next_group_id &&
                   selectionGroupsEqual(lhs.groups, rhs.groups);
        }

        size_t tensorNumel(const std::shared_ptr<lfs::core::Tensor>& tensor) {
            return (tensor && tensor->is_valid()) ? tensor->numel() : 0;
        }

        size_t tensorNumel(const lfs::core::Tensor* tensor) {
            return (tensor && tensor->is_valid()) ? tensor->numel() : 0;
        }

        lfs::core::Tensor normalizeMaskTensor(lfs::core::Tensor tensor,
                                              const size_t total_size,
                                              const lfs::core::Device device,
                                              const lfs::core::DataType dtype) {
            auto normalized_dtype = tensor.dtype() == dtype ? tensor : tensor.to(dtype);
            if (normalized_dtype.numel() == total_size) {
                return normalized_dtype;
            }

            auto normalized = lfs::core::Tensor::zeros({total_size}, device, dtype);
            const size_t copy_count = std::min(total_size, normalized_dtype.numel());
            if (copy_count > 0 && normalized_dtype.ndim() == 1) {
                normalized.slice(0, 0, copy_count).copy_from(normalized_dtype.slice(0, 0, copy_count));
            }
            return normalized;
        }

        lfs::core::Tensor materializeMaskTensor(const std::shared_ptr<lfs::core::Tensor>& tensor,
                                                const size_t total_size,
                                                const lfs::core::Device device,
                                                const lfs::core::DataType dtype) {
            if (tensor && tensor->is_valid()) {
                auto materialized = tensor->device() == device ? *tensor : tensor->to(device);
                return normalizeMaskTensor(std::move(materialized), total_size, device, dtype);
            }
            return total_size > 0 ? lfs::core::Tensor::zeros({total_size}, device, dtype) : lfs::core::Tensor{};
        }

        lfs::core::Tensor materializeMaskTensor(const lfs::core::Tensor* tensor,
                                                const size_t total_size,
                                                const lfs::core::Device device,
                                                const lfs::core::DataType dtype) {
            if (tensor && tensor->is_valid()) {
                auto materialized = tensor->device() == device ? *tensor : tensor->to(device);
                return normalizeMaskTensor(std::move(materialized), total_size, device, dtype);
            }
            return total_size > 0 ? lfs::core::Tensor::zeros({total_size}, device, dtype) : lfs::core::Tensor{};
        }

        TensorSwapStorage buildTensorSwapStorage(const std::shared_ptr<lfs::core::Tensor>& before,
                                                 const lfs::core::Tensor* after,
                                                 const size_t total_size,
                                                 const lfs::core::Device fallback_device,
                                                 const lfs::core::DataType dtype,
                                                 const bool before_present,
                                                 const bool after_present) {
            TensorSwapStorage storage;
            storage.total_size = total_size;
            storage.device = fallback_device;
            storage.dtype = dtype;
            storage.before_present = before_present;
            storage.after_present = after_present;

            if (total_size == 0) {
                return storage;
            }

            const lfs::core::Device device =
                (after && after->is_valid()) ? after->device()
                                             : ((before && before->is_valid()) ? before->device() : fallback_device);
            storage.device = device;

            auto before_tensor = materializeMaskTensor(before, total_size, device, dtype);
            auto after_tensor = materializeMaskTensor(after, total_size, device, dtype);
            auto changed_mask =
                ((dtype == lfs::core::DataType::UInt8) || (dtype == lfs::core::DataType::Bool))
                    ? before_tensor.to(lfs::core::DataType::Int32).ne(after_tensor.to(lfs::core::DataType::Int32))
                    : before_tensor.ne(after_tensor);
            auto changed_indices = changed_mask.nonzero();
            if (changed_indices.is_valid() && changed_indices.ndim() == 2 && changed_indices.size(1) == 1) {
                changed_indices = changed_indices.squeeze(1);
            }

            const size_t changed_count = changed_indices.is_valid() ? changed_indices.numel() : 0;
            if (changed_count == 0) {
                if (before_present != after_present) {
                    storage.mode = TensorSwapStorageMode::DENSE;
                    storage.stored_values = std::move(before_tensor);
                }
                return storage;
            }

            auto indices_int32 = changed_indices.dtype() == lfs::core::DataType::Int32
                                     ? changed_indices.contiguous()
                                     : changed_indices.to(lfs::core::DataType::Int32).contiguous();
            const size_t sparse_bytes =
                indices_int32.bytes() + (changed_count * lfs::core::dtype_size(dtype));
            const size_t dense_bytes = before_tensor.bytes();

            if (sparse_bytes < dense_bytes) {
                storage.mode = TensorSwapStorageMode::SPARSE;
                storage.indices = std::move(indices_int32);
                const auto max_index = storage.indices.max().item<int32_t>();
                if (max_index < 0) {
                    throw std::runtime_error("Cannot capture sparse tensor history with negative index");
                }
                storage.max_index = static_cast<size_t>(max_index);
                storage.stored_values = before_tensor.index_select(0, storage.indices).contiguous();
            } else {
                storage.mode = TensorSwapStorageMode::DENSE;
                storage.stored_values = std::move(before_tensor);
            }

            return storage;
        }

        TensorSwapStorage buildDenseTensorSwapStorage(const std::shared_ptr<lfs::core::Tensor>& before,
                                                      const lfs::core::Tensor* after,
                                                      const size_t total_size,
                                                      const lfs::core::Device fallback_device,
                                                      const lfs::core::DataType dtype,
                                                      const bool before_present,
                                                      const bool after_present) {
            TensorSwapStorage storage;
            storage.mode = TensorSwapStorageMode::DENSE;
            storage.total_size = total_size;
            storage.device = fallback_device;
            storage.dtype = dtype;
            storage.before_present = before_present;
            storage.after_present = after_present;

            if (total_size == 0) {
                storage.mode = TensorSwapStorageMode::NONE;
                return storage;
            }

            const lfs::core::Device device =
                (after && after->is_valid()) ? after->device()
                                             : ((before && before->is_valid()) ? before->device() : fallback_device);
            storage.device = device;
            if (before_present) {
                storage.stored_values = materializeMaskTensor(before, total_size, device, dtype);
            }
            return storage;
        }

        void applyTensorSwapStorage(lfs::core::Tensor& live_tensor, TensorSwapStorage& storage) {
            switch (storage.mode) {
            case TensorSwapStorageMode::DENSE: {
                if (!live_tensor.is_valid()) {
                    live_tensor = lfs::core::Tensor::zeros({storage.total_size}, storage.device, storage.dtype);
                }
                if (!storage.stored_values.is_valid()) {
                    storage.stored_values =
                        lfs::core::Tensor::zeros({storage.total_size}, storage.device, storage.dtype);
                }
                std::swap(live_tensor, storage.stored_values);
                return;
            }
            case TensorSwapStorageMode::SPARSE: {
                if (!storage.indices.is_valid() || storage.indices.numel() == 0) {
                    return;
                }
                if (!live_tensor.is_valid()) {
                    throw std::runtime_error("Cannot replay sparse tensor history against a missing tensor");
                }
                if (live_tensor.numel() < storage.total_size) {
                    throw std::runtime_error("Cannot replay sparse tensor history after tensor resized");
                }
                if (!storage.stored_values.is_valid() || storage.stored_values.numel() != storage.indices.numel()) {
                    throw std::runtime_error("Cannot replay sparse tensor history with invalid stored values");
                }

                if (!storage.max_index || *storage.max_index >= live_tensor.numel()) {
                    throw std::runtime_error("Cannot replay sparse tensor history: indices out of bounds");
                }

                auto current_values = live_tensor.index_select(0, storage.indices).contiguous();
                live_tensor.scatter_(0, storage.indices, storage.stored_values);
                storage.stored_values = std::move(current_values);
                return;
            }
            case TensorSwapStorageMode::NONE:
            default:
                return;
            }
        }

        UndoMemoryBreakdown estimateSplatDataMemory(const lfs::core::SplatData& splat) {
            UndoMemoryBreakdown total;
            total += tensorMemory(splat.means_raw());
            total += tensorMemory(splat.sh0_raw());
            total += tensorMemory(splat.shN_raw());
            total += tensorMemory(splat.scaling_raw());
            total += tensorMemory(splat.rotation_raw());
            total += tensorMemory(splat.opacity_raw());
            total += tensorMemory(splat.deleted());
            total += tensorMemory(splat._densification_info);
            return total;
        }

        void offloadSplatData(lfs::core::SplatData& splat) {
            offloadTensor(splat.means_raw());
            offloadTensor(splat.sh0_raw());
            offloadTensor(splat.shN_raw());
            offloadTensor(splat.scaling_raw());
            offloadTensor(splat.rotation_raw());
            offloadTensor(splat.opacity_raw());
            offloadTensor(splat.deleted());
            offloadTensor(splat._densification_info);
        }

        void restoreSplatDataToDevice(lfs::core::SplatData& splat, const lfs::core::Device device) {
            restoreTensorToDevice(splat.means_raw(), device);
            restoreTensorToDevice(splat.sh0_raw(), device);
            restoreTensorToDevice(splat.shN_raw(), device);
            restoreTensorToDevice(splat.scaling_raw(), device);
            restoreTensorToDevice(splat.rotation_raw(), device);
            restoreTensorToDevice(splat.opacity_raw(), device);
            restoreTensorToDevice(splat.deleted(), device);
            restoreTensorToDevice(splat._densification_info, device);
        }

        UndoMemoryBreakdown estimatePointCloudMemory(const lfs::core::PointCloud& point_cloud) {
            UndoMemoryBreakdown total;
            total += tensorMemory(point_cloud.means);
            total += tensorMemory(point_cloud.colors);
            total += tensorMemory(point_cloud.normals);
            total += tensorMemory(point_cloud.sh0);
            total += tensorMemory(point_cloud.shN);
            total += tensorMemory(point_cloud.opacity);
            total += tensorMemory(point_cloud.scaling);
            total += tensorMemory(point_cloud.rotation);
            return total;
        }

        void offloadPointCloud(lfs::core::PointCloud& point_cloud) {
            offloadTensor(point_cloud.means);
            offloadTensor(point_cloud.colors);
            offloadTensor(point_cloud.normals);
            offloadTensor(point_cloud.sh0);
            offloadTensor(point_cloud.shN);
            offloadTensor(point_cloud.opacity);
            offloadTensor(point_cloud.scaling);
            offloadTensor(point_cloud.rotation);
        }

        void restorePointCloudToDevice(lfs::core::PointCloud& point_cloud, const lfs::core::Device device) {
            restoreTensorToDevice(point_cloud.means, device);
            restoreTensorToDevice(point_cloud.colors, device);
            restoreTensorToDevice(point_cloud.normals, device);
            restoreTensorToDevice(point_cloud.sh0, device);
            restoreTensorToDevice(point_cloud.shN, device);
            restoreTensorToDevice(point_cloud.opacity, device);
            restoreTensorToDevice(point_cloud.scaling, device);
            restoreTensorToDevice(point_cloud.rotation, device);
        }

        UndoMemoryBreakdown estimateMeshMemory(const lfs::core::MeshData& mesh) {
            UndoMemoryBreakdown total;
            total += tensorMemory(mesh.vertices);
            total += tensorMemory(mesh.normals);
            total += tensorMemory(mesh.tangents);
            total += tensorMemory(mesh.texcoords);
            total += tensorMemory(mesh.colors);
            total += tensorMemory(mesh.indices);
            return total;
        }

        void offloadMesh(lfs::core::MeshData& mesh) {
            offloadTensor(mesh.vertices);
            offloadTensor(mesh.normals);
            offloadTensor(mesh.tangents);
            offloadTensor(mesh.texcoords);
            offloadTensor(mesh.colors);
            offloadTensor(mesh.indices);
        }

        void restoreMeshToDevice(lfs::core::MeshData& mesh, const lfs::core::Device device) {
            restoreTensorToDevice(mesh.vertices, device);
            restoreTensorToDevice(mesh.normals, device);
            restoreTensorToDevice(mesh.tangents, device);
            restoreTensorToDevice(mesh.texcoords, device);
            restoreTensorToDevice(mesh.colors, device);
            restoreTensorToDevice(mesh.indices, device);
        }

        UndoMemoryBreakdown estimateCameraMemory(const SceneGraphCameraSnapshot& camera) {
            UndoMemoryBreakdown total;
            total += tensorMemory(camera.R);
            total += tensorMemory(camera.T);
            total += tensorMemory(camera.radial_distortion);
            total += tensorMemory(camera.tangential_distortion);
            if (camera.mask_asset)
                total.cpu_bytes += camera.mask_asset->bytes;
            return total;
        }

        void offloadCamera(SceneGraphCameraSnapshot& camera) {
            offloadTensor(camera.R);
            offloadTensor(camera.T);
            offloadTensor(camera.radial_distortion);
            offloadTensor(camera.tangential_distortion);
        }

        void restoreCameraToDevice(SceneGraphCameraSnapshot& camera) {
            restoreTensorToDevice(camera.R, camera.device);
            restoreTensorToDevice(camera.T, camera.device);
            restoreTensorToDevice(camera.radial_distortion, camera.device);
            restoreTensorToDevice(camera.tangential_distortion, camera.device);
        }

        std::unique_ptr<lfs::core::SplatData> cloneSplatData(const lfs::core::SplatData& src) {
            return std::make_unique<lfs::core::SplatData>(src.clone());
        }

        std::unique_ptr<lfs::core::SplatData> cloneRendererReadySplatData(
            const SceneGraphNodeSnapshot& snapshot,
            const lfs::core::SplatData& src,
            const lfs::core::SplatTensorAllocator& allocator) {
            auto cloned = snapshot.shared_model && src.means_raw().device() != snapshot.payload_device
                              ? std::make_unique<lfs::core::SplatData>(src.to(snapshot.payload_device))
                              : cloneSplatData(src);
            if (const auto& mask = snapshot.deleted_mask_override) {
                cloned->deleted() = mask->is_valid() ? mask->to(cloned->means_raw().device())
                                                     : lfs::core::Tensor{};
                cloned->notify_deleted_mask_changed();
                cloned->refresh_deleted_count();
            }
            if (!allocator) {
                return cloned;
            }

            lfs::core::param::TrainingParameters params;
            params.optimization.max_cap = 0;
            if (auto migrated = lfs::training::migrateTrainingModelToAllocator(params, *cloned, allocator);
                !migrated) {
                throw std::runtime_error("Failed to prepare restored splat tensors for rendering: " +
                                         migrated.error());
            }
            return cloned;
        }

        std::shared_ptr<lfs::core::PointCloud> clonePointCloud(const lfs::core::PointCloud& src) {
            auto cloned = std::make_shared<lfs::core::PointCloud>();
            cloned->means = src.means.is_valid() ? src.means.clone() : src.means;
            cloned->colors = src.colors.is_valid() ? src.colors.clone() : src.colors;
            cloned->normals = src.normals.is_valid() ? src.normals.clone() : src.normals;
            cloned->emit_zero_normals = src.emit_zero_normals;
            cloned->sh0 = src.sh0.is_valid() ? src.sh0.clone() : src.sh0;
            cloned->shN = src.shN.is_valid() ? src.shN.clone() : src.shN;
            cloned->opacity = src.opacity.is_valid() ? src.opacity.clone() : src.opacity;
            cloned->scaling = src.scaling.is_valid() ? src.scaling.clone() : src.scaling;
            cloned->rotation = src.rotation.is_valid() ? src.rotation.clone() : src.rotation;
            cloned->attribute_names = src.attribute_names;
            return cloned;
        }

        std::shared_ptr<lfs::core::MeshData> cloneMeshData(const lfs::core::MeshData& src) {
            auto cloned = std::make_shared<lfs::core::MeshData>();
            cloned->vertices = src.vertices.is_valid() ? src.vertices.clone() : src.vertices;
            cloned->normals = src.normals.is_valid() ? src.normals.clone() : src.normals;
            cloned->tangents = src.tangents.is_valid() ? src.tangents.clone() : src.tangents;
            cloned->texcoords = src.texcoords.is_valid() ? src.texcoords.clone() : src.texcoords;
            cloned->colors = src.colors.is_valid() ? src.colors.clone() : src.colors;
            cloned->indices = src.indices.is_valid() ? src.indices.clone() : src.indices;
            cloned->materials = src.materials;
            cloned->submeshes = src.submeshes;
            cloned->texture_images = src.texture_images;
            cloned->generation_.store(src.generation(), std::memory_order_relaxed);
            return cloned;
        }

        SceneGraphCameraSnapshot captureCameraSnapshot(const lfs::core::Camera& camera) {
            SceneGraphCameraSnapshot snapshot;
            snapshot.R = camera.R().clone();
            snapshot.T = camera.T().clone();
            snapshot.radial_distortion =
                camera.radial_distortion().is_valid() ? camera.radial_distortion().clone() : lfs::core::Tensor{};
            snapshot.tangential_distortion =
                camera.tangential_distortion().is_valid() ? camera.tangential_distortion().clone() : lfs::core::Tensor{};
            snapshot.device = camera.R().device();
            snapshot.camera_model_type = camera.camera_model_type();
            snapshot.image_name = camera.image_name();
            snapshot.image_path = camera.image_path();
            snapshot.mask_path = camera.mask_path();
            snapshot.mask_asset_uuid = camera.mask_asset_uuid();
            snapshot.mask_asset_owner = camera.mask_asset_owner();
            snapshot.extra_mask_paths = camera.extra_mask_paths();
            snapshot.depth_path = camera.depth_path();
            snapshot.normal_path = camera.normal_path();
            snapshot.depth_prior_size = camera.depth_prior_size();
            snapshot.normal_prior_size = camera.normal_prior_size();
            snapshot.has_image = camera.has_image();
            snapshot.has_alpha = camera.has_alpha();
            snapshot.capture_seconds = camera.capture_seconds();
            snapshot.split = camera.split();
            snapshot.focal_x = camera.focal_x();
            snapshot.focal_y = camera.focal_y();
            snapshot.center_x = camera.center_x();
            snapshot.center_y = camera.center_y();
            snapshot.camera_width = camera.camera_width();
            snapshot.camera_height = camera.camera_height();
            snapshot.image_width = camera.image_width();
            snapshot.image_height = camera.image_height();
            snapshot.uid = camera.uid();
            snapshot.camera_id = camera.camera_id();
            snapshot.undistort_precomputed = camera.is_undistort_precomputed();
            snapshot.undistort_prepared = camera.is_undistort_prepared();
            if (snapshot.undistort_precomputed)
                snapshot.undistort_params = camera.undistort_params();
            return snapshot;
        }

        std::shared_ptr<lfs::core::Camera> restoreCamera(const SceneGraphCameraSnapshot& snapshot) {
            if (snapshot.mask_asset)
                snapshot.mask_asset->restore();
            const auto& undistort = snapshot.undistort_params;
            const bool prepared = snapshot.undistort_precomputed && snapshot.undistort_prepared;
            // A prepared camera reports its undistorted grid; preparing it again starts from the source lens.
            const bool from_source = prepared && undistort.src_width > 0 && undistort.src_height > 0;
            auto camera = std::make_shared<lfs::core::Camera>(
                snapshot.R.clone(),
                snapshot.T.clone(),
                from_source ? undistort.src_fx : snapshot.focal_x,
                from_source ? undistort.src_fy : snapshot.focal_y,
                from_source ? undistort.src_cx : snapshot.center_x,
                from_source ? undistort.src_cy : snapshot.center_y,
                snapshot.radial_distortion.is_valid() ? snapshot.radial_distortion.clone() : lfs::core::Tensor{},
                snapshot.tangential_distortion.is_valid() ? snapshot.tangential_distortion.clone() : lfs::core::Tensor{},
                snapshot.camera_model_type,
                snapshot.image_name,
                snapshot.image_path,
                snapshot.mask_path,
                from_source ? undistort.src_width : snapshot.camera_width,
                from_source ? undistort.src_height : snapshot.camera_height,
                snapshot.uid,
                snapshot.camera_id,
                snapshot.depth_path,
                snapshot.normal_path);
            camera->set_has_image(snapshot.has_image);
            camera->set_has_alpha(snapshot.has_alpha);
            camera->set_prior_sizes(snapshot.depth_prior_size, snapshot.normal_prior_size);
            camera->set_capture_seconds(snapshot.capture_seconds);
            if (prepared) {
                // The snapshot already holds the final grid, so the image file must not rescale it again.
                camera->adopt_undistortion(undistort, lfs::core::Camera::UndistortDestination::Explicit);
                camera->prepare_undistortion();
            } else if (snapshot.undistort_precomputed) {
                camera->adopt_undistortion(undistort);
            } else if (lfs::io::undistortion_key(*camera)) {
                camera->precompute_undistortion(0.0f);
            }
            camera->set_split(snapshot.split);
            camera->set_mask_path(snapshot.mask_path, snapshot.mask_asset_uuid, snapshot.mask_asset_owner);
            camera->set_extra_mask_paths(snapshot.extra_mask_paths);
            camera->set_image_dimensions(snapshot.image_width, snapshot.image_height);
            return camera;
        }

        SceneGraphNodeMetadataSnapshot captureNodeMetadataSnapshot(const SceneManager& scene_manager,
                                                                   const lfs::core::SceneNode& node) {
            SceneGraphNodeMetadataSnapshot snapshot;
            snapshot.uuid = node.uuid;
            snapshot.name = node.name;
            snapshot.parent_name.clear();
            snapshot.local_transform = node.local_transform.get();
            snapshot.visible = node.visible.get();
            snapshot.locked = node.locked.get();
            snapshot.training_enabled = node.training_enabled;
            snapshot.payload_diverged = node.payload_diverged;
            snapshot.point_cloud_source = node.point_cloud_source;

            if (node.parent_id != lfs::core::NULL_NODE) {
                if (const auto* parent = scene_manager.getScene().getNodeById(node.parent_id)) {
                    snapshot.parent_uuid = parent->uuid;
                    snapshot.parent_name = parent->name;
                    const auto& siblings = parent->children;
                    const auto it = std::find(siblings.begin(), siblings.end(), node.id);
                    if (it != siblings.end())
                        snapshot.order_index = static_cast<int>(std::distance(siblings.begin(), it));
                }
            } else {
                const auto roots = scene_manager.getScene().getRootNodes();
                const auto it = std::find(roots.begin(), roots.end(), node.id);
                if (it != roots.end())
                    snapshot.order_index = static_cast<int>(std::distance(roots.begin(), it));
            }

            if (auto path = scene_manager.getPlyPath(node.uuid); path) {
                snapshot.source_path = *path;
            }

            return snapshot;
        }

        [[nodiscard]] bool isSequencerProjectionNode(const lfs::core::NodeType type) {
            return type == lfs::core::NodeType::KEYFRAME ||
                   type == lfs::core::NodeType::KEYFRAME_GROUP;
        }

        // Transient nodes and everything under them are not part of the
        // document. They come and go without history, so history neither
        // checks nor removes them, and whole-scene captures leave them out.
        [[nodiscard]] bool isTransientSubtree(const lfs::core::Scene& scene,
                                              const lfs::core::SceneNode& node) {
            for (const auto* current = &node; current; current = scene.getNodeById(current->parent_id)) {
                if (current->transient) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] bool isTransientOnly(const lfs::core::Scene& scene,
                                           const lfs::core::SceneNode& node) {
            return node.transient && std::ranges::all_of(node.children, [&](const lfs::core::NodeId child_id) {
                       const auto* child = scene.getNodeById(child_id);
                       return !child || isTransientOnly(scene, *child);
                   });
        }

        size_t documentSelectionSize(const lfs::core::Scene& scene) {
            size_t count = 0;
            for (const auto* node : scene.getNodes()) {
                if (node->type == lfs::core::NodeType::SPLAT && !isTransientSubtree(scene, *node))
                    count += node->gaussian_count.load(std::memory_order_acquire);
            }
            return count;
        }

        // Rendering uses scene-wide offsets. History stores only document rows,
        // then restores their current offsets after transient nodes change.
        std::shared_ptr<lfs::core::Tensor> mapDocumentSelection(
            const lfs::core::Scene& scene,
            const std::shared_ptr<lfs::core::Tensor>& mask,
            const bool to_document) {
            const auto document_size = documentSelectionSize(scene);
            const auto scene_size = scene.getSelectionGaussianCount();
            if (!mask || !mask->is_valid() || document_size == scene_size)
                return mask;
            if (mask->ndim() != 1 || mask->numel() != (to_document ? scene_size : document_size))
                throw HistoryStaleEntryError("Cannot map selection history after scene topology changed");
            auto result = lfs::core::Tensor::zeros(
                {to_document ? document_size : scene_size}, mask->device(), mask->dtype());
            size_t scene_offset = 0, document_offset = 0;
            for (const auto* node : scene.getNodes()) {
                if (node->type != lfs::core::NodeType::SPLAT)
                    continue;
                const auto count = node->gaussian_count.load(std::memory_order_acquire);
                if (count && !isTransientSubtree(scene, *node)) {
                    const auto source = to_document ? scene_offset : document_offset;
                    const auto target = to_document ? document_offset : scene_offset;
                    result.slice(0, target, target + count).copy_from(mask->slice(0, source, source + count));
                    document_offset += count;
                }
                scene_offset += count;
            }
            return std::make_shared<lfs::core::Tensor>(std::move(result));
        }

        // The training model as the document knows it: none while a transient
        // preview is bound.
        [[nodiscard]] lfs::core::Uuid documentTrainingModelUuid(const lfs::core::Scene& scene) {
            const auto* const bound = scene.getNodeByUuid(scene.getTrainingModelNodeUuid());
            return bound && isTransientSubtree(scene, *bound) ? lfs::core::Uuid{}
                                                              : scene.getTrainingModelNodeUuid();
        }

        // order_index is the position of the node among its live siblings, or -1.
        SceneGraphNodeSnapshot captureNodeSnapshot(const SceneManager& scene_manager,
                                                   const lfs::core::SceneNode& node,
                                                   const int order_index,
                                                   const SceneGraphCaptureMode mode,
                                                   const lfs::core::Scene::PerNodeSelectionSlices& selection_slices,
                                                   const std::unordered_set<lfs::core::Uuid>& payload_uuids,
                                                   const bool capture_all_payloads,
                                                   const bool exclude_sequencer_projection,
                                                   const bool capture_splat_payload_on_cpu) {
            SceneGraphNodeSnapshot snapshot;
            snapshot.uuid = node.uuid;
            snapshot.id = node.id;
            snapshot.name = node.name;
            snapshot.type = node.type;
            snapshot.local_transform = node.local_transform.get();
            snapshot.visible = node.visible.get();
            snapshot.locked = node.locked.get();
            snapshot.training_enabled = node.training_enabled;
            snapshot.payload_diverged = node.payload_diverged;
            snapshot.point_cloud_source = node.point_cloud_source;
            snapshot.transient = node.transient;
            snapshot.gaussian_count = node.gaussian_count.load(std::memory_order_acquire);
            snapshot.centroid = node.centroid;

            if (node.parent_id != lfs::core::NULL_NODE) {
                if (const auto* parent = scene_manager.getScene().getNodeById(node.parent_id)) {
                    snapshot.parent_uuid = parent->uuid;
                    snapshot.parent_name = parent->name;
                    snapshot.order_index = order_index;
                }
            } else {
                snapshot.order_index = order_index;
            }

            if (auto path = scene_manager.getPlyPath(node.uuid); path) {
                snapshot.source_path = *path;
            }

            if (const auto slice = selection_slices.find(node.uuid);
                slice != selection_slices.end()) {
                snapshot.selection_slice = std::make_shared<lfs::core::Tensor>(slice->second);
                snapshot.selection_slice_device = slice->second.device();
            }

            const bool capture_payload = mode == SceneGraphCaptureMode::FULL &&
                                         (capture_all_payloads || payload_uuids.contains(node.uuid));
            if (capture_payload) {
                snapshot.payload_hydration = node.payload_hydration;
            }
            if (capture_payload && node.model) {
                snapshot.payload_device = node.model->means_raw().device();
                if (capture_splat_payload_on_cpu) {
                    snapshot.shared_model = std::make_shared<const lfs::core::SplatData>(
                        node.model->to(lfs::core::Device::CPU));
                } else {
                    snapshot.model = cloneSplatData(*node.model);
                }
            }
            if (capture_payload && node.point_cloud) {
                snapshot.payload_device = node.point_cloud->means.device();
                snapshot.point_cloud = clonePointCloud(*node.point_cloud);
            }
            snapshot.collision = node.collision;
            if (capture_payload && node.mesh) {
                snapshot.payload_device = node.mesh->vertices.device();
                snapshot.mesh = cloneMeshData(*node.mesh);
            }
            if (capture_payload && node.cropbox) {
                snapshot.cropbox = std::make_unique<lfs::core::CropBoxData>(*node.cropbox);
            }
            if (capture_payload && node.ellipsoid) {
                snapshot.ellipsoid = std::make_unique<lfs::core::EllipsoidData>(*node.ellipsoid);
            }
            if (capture_payload && node.crop_polygon) {
                snapshot.crop_polygon = std::make_unique<lfs::core::CropPolygonData>(*node.crop_polygon);
            }
            if (capture_payload && node.keyframe) {
                snapshot.keyframe = std::make_unique<lfs::core::KeyframeData>(*node.keyframe);
            }
            if (capture_payload && node.camera) {
                snapshot.camera = captureCameraSnapshot(*node.camera);
                if (snapshot.camera->mask_asset_uuid)
                    snapshot.camera->mask_asset = scene_manager.retainCameraMaskAsset(*snapshot.camera->mask_asset_uuid);
            }

            for (size_t i = 0; i < node.children.size(); ++i) {
                if (const auto* child = scene_manager.getScene().getNodeById(node.children[i]);
                    child && (!exclude_sequencer_projection || !isSequencerProjectionNode(child->type))) {
                    snapshot.children.push_back(
                        captureNodeSnapshot(scene_manager, *child, static_cast<int>(i), mode, selection_slices,
                                            payload_uuids, capture_all_payloads, exclude_sequencer_projection,
                                            capture_splat_payload_on_cpu));
                }
            }

            return snapshot;
        }

        const lfs::core::SplatData* snapshotSplatModel(const SceneGraphNodeSnapshot& snapshot) {
            return snapshot.model ? snapshot.model.get() : snapshot.shared_model.get();
        }

        struct SnapshotTraversalNode {
            const SceneGraphNodeSnapshot* snapshot = nullptr;
            const SceneGraphNodeSnapshot* tree_parent = nullptr;
            int order_index = -1;
        };

        struct PreparedRestoreNode {
            const SceneGraphNodeSnapshot* snapshot = nullptr;
            lfs::core::Uuid parent_uuid;
            int order_index = -1;
            lfs::core::Scene::RestoreNodeDesc desc;
        };

        struct SceneGraphRestorePlan {
            std::vector<PreparedRestoreNode> nodes;
            lfs::core::SplatTensorAllocator combined_model_allocator;
            lfs::core::Scene::PerNodeSelectionSlices selection_slices;
            bool restores_deferred_payload = false;
        };

        void flattenSnapshotTree(const SceneGraphNodeSnapshot& snapshot,
                                 const SceneGraphNodeSnapshot* tree_parent,
                                 const int order_index,
                                 std::vector<SnapshotTraversalNode>& result) {
            result.push_back(SnapshotTraversalNode{
                .snapshot = &snapshot,
                .tree_parent = tree_parent,
                .order_index = snapshot.order_index >= 0 ? snapshot.order_index : order_index,
            });
            for (size_t i = 0; i < snapshot.children.size(); ++i) {
                flattenSnapshotTree(snapshot.children[i], &snapshot, static_cast<int>(i), result);
            }
        }

        std::vector<SnapshotTraversalNode> flattenSnapshotState(const SceneGraphStateSnapshot& state) {
            std::vector<SnapshotTraversalNode> result;
            for (size_t i = 0; i < state.roots.size(); ++i) {
                flattenSnapshotTree(state.roots[i], nullptr, static_cast<int>(i), result);
            }
            return result;
        }

        bool snapshotContainsSplat(const SceneGraphNodeSnapshot& snapshot) {
            if (snapshot.type == lfs::core::NodeType::SPLAT) {
                return true;
            }
            return std::ranges::any_of(snapshot.children, [](const auto& child) {
                return snapshotContainsSplat(child);
            });
        }

        bool snapshotStateContainsSplat(const SceneGraphStateSnapshot& state) {
            return std::ranges::any_of(state.roots, [](const auto& root) {
                return snapshotContainsSplat(root);
            });
        }

        bool snapshotContainsMesh(const SceneGraphNodeSnapshot& snapshot) {
            return snapshot.type == lfs::core::NodeType::MESH ||
                   std::ranges::any_of(snapshot.children, snapshotContainsMesh);
        }

        void validateSnapshotPayload(const SceneGraphNodeSnapshot& snapshot,
                                     const bool require_payload) {
            if (!require_payload) {
                return;
            }
            switch (snapshot.type) {
            case lfs::core::NodeType::COLLISION:
                if (!snapshot.collision)
                    throw HistoryCorruptionError("Collision payload is missing");
                break;
            case lfs::core::NodeType::POINTCLOUD:
                if (!snapshot.point_cloud &&
                    snapshot.payload_hydration != lfs::core::PayloadHydrationState::Unloaded) {
                    throw HistoryCorruptionError(
                        "Cannot restore point-cloud node '" + snapshot.name + "': payload is missing");
                }
                break;
            case lfs::core::NodeType::MESH:
                if (!snapshot.mesh &&
                    snapshot.payload_hydration != lfs::core::PayloadHydrationState::Unloaded) {
                    throw HistoryCorruptionError(
                        "Cannot restore mesh node '" + snapshot.name + "': payload is missing");
                }
                break;
            case lfs::core::NodeType::CROPBOX:
                if (!snapshot.cropbox) {
                    throw HistoryCorruptionError(
                        "Cannot restore crop-box node '" + snapshot.name + "': payload is missing");
                }
                break;
            case lfs::core::NodeType::ELLIPSOID:
                if (!snapshot.ellipsoid) {
                    throw HistoryCorruptionError(
                        "Cannot restore ellipsoid node '" + snapshot.name + "': payload is missing");
                }
                break;
            case lfs::core::NodeType::CROP_POLYGON:
                if (!snapshot.crop_polygon) {
                    throw HistoryCorruptionError(
                        "Cannot restore crop polygon node '" + snapshot.name + "': payload is missing");
                }
                break;
            case lfs::core::NodeType::CAMERA:
                if (!snapshot.camera) {
                    throw HistoryCorruptionError(
                        "Cannot restore camera node '" + snapshot.name + "': payload is missing");
                }
                break;
            case lfs::core::NodeType::KEYFRAME:
                if (!snapshot.keyframe) {
                    throw HistoryCorruptionError(
                        "Cannot restore keyframe node '" + snapshot.name + "': payload is missing");
                }
                break;
            case lfs::core::NodeType::SPLAT:
            case lfs::core::NodeType::GROUP:
            case lfs::core::NodeType::DATASET:
            case lfs::core::NodeType::CAMERA_GROUP:
            case lfs::core::NodeType::IMAGE_GROUP:
            case lfs::core::NodeType::IMAGE:
            case lfs::core::NodeType::KEYFRAME_GROUP:
            case lfs::core::NodeType::PLY_SEQUENCE:
                break;
            }
        }

        void collectSnapshotUuids(const SceneGraphNodeSnapshot& snapshot,
                                  std::unordered_set<lfs::core::Uuid>& result) {
            if (!snapshot.uuid.is_nil()) {
                result.insert(snapshot.uuid);
            }
            for (const auto& child : snapshot.children) {
                collectSnapshotUuids(child, result);
            }
        }

        std::unordered_set<lfs::core::Uuid> uuidsToRemove(
            const SceneGraphStateSnapshot& desired,
            const SceneGraphStateSnapshot& current) {
            std::unordered_set<lfs::core::Uuid> desired_uuids;
            for (const auto& root : desired.roots)
                collectSnapshotUuids(root, desired_uuids);

            std::unordered_set<lfs::core::Uuid> result;
            for (const auto& root : current.roots) {
                collectSnapshotUuids(root, result);
            }
            std::erase_if(result, [&](const lfs::core::Uuid& uuid) {
                return desired_uuids.contains(uuid);
            });
            return result;
        }

        SceneGraphRestorePlan prepareRestorePlan(
            const SceneManager& scene_manager,
            const SceneGraphStateSnapshot& desired,
            const std::unordered_set<lfs::core::Uuid>& uuids_to_remove) {
            const auto& scene = scene_manager.getScene();
            const auto flattened = flattenSnapshotState(desired);

            std::unordered_set<std::string> reserved_names;
            std::unordered_set<lfs::core::Uuid> available_uuids;
            for (const auto* live : scene.getNodes()) {
                assert(live);
                if (uuids_to_remove.contains(live->uuid)) {
                    continue;
                }
                reserved_names.insert(live->name);
                available_uuids.insert(live->uuid);
            }

            std::unordered_set<lfs::core::Uuid> desired_uuids;
            desired_uuids.reserve(flattened.size());
            for (const auto& item : flattened) {
                const auto& snapshot = *item.snapshot;
                if (snapshot.uuid.is_nil()) {
                    throw HistoryCorruptionError(
                        "Cannot restore scene node '" + snapshot.name + "': snapshot UUID is nil");
                }
                if (!desired_uuids.insert(snapshot.uuid).second) {
                    throw HistoryCorruptionError(
                        "Cannot restore scene graph: duplicate snapshot UUID " + snapshot.uuid.to_string());
                }
            }

            SceneGraphRestorePlan plan;
            plan.nodes.reserve(flattened.size());

            for (const auto& item : flattened) {
                const auto& snapshot = *item.snapshot;
                plan.restores_deferred_payload |=
                    snapshot.payload_hydration == lfs::core::PayloadHydrationState::Unloaded;
                if (snapshot.name.empty()) {
                    throw HistoryCorruptionError(
                        "Cannot restore scene node " + snapshot.uuid.to_string() + ": display name is empty");
                }

                lfs::core::Uuid resolved_parent_uuid;
                if (item.tree_parent) {
                    const auto& tree_parent = *item.tree_parent;
                    if (snapshot.parent_uuid != tree_parent.uuid) {
                        throw HistoryCorruptionError(
                            "Cannot restore scene node '" + snapshot.name +
                            "': parent UUID disagrees with snapshot tree order");
                    }
                    resolved_parent_uuid = tree_parent.uuid;
                } else {
                    resolved_parent_uuid = snapshot.parent_uuid;
                }

                if (!resolved_parent_uuid.is_nil() && !available_uuids.contains(resolved_parent_uuid)) {
                    throw HistoryCorruptionError(
                        "Cannot restore scene node '" + snapshot.name + "': parent UUID " +
                        resolved_parent_uuid.to_string() + " is not resolvable in restore order");
                }

                const auto* existing = scene.getNodeByUuid(snapshot.uuid);
                validateSnapshotPayload(snapshot,
                                        !existing || existing->type != snapshot.type);

                if (snapshot.selection_slice) {
                    if (snapshot.type != lfs::core::NodeType::SPLAT) {
                        throw HistoryCorruptionError(
                            "Cannot restore scene node '" + snapshot.name +
                            "': non-SPLAT snapshot has a selection slice");
                    }
                    if (!snapshot.selection_slice->is_valid()) {
                        throw HistoryCorruptionError(
                            "Cannot restore scene node '" + snapshot.name +
                            "': selection slice is invalid");
                    }
                    try {
                        const auto [slice_it, inserted] = plan.selection_slices.emplace(
                            snapshot.uuid, snapshot.selection_slice->clone());
                        (void)slice_it;
                        if (!inserted) {
                            throw HistoryCorruptionError(
                                "Cannot restore scene graph: duplicate selection slice UUID " +
                                snapshot.uuid.to_string());
                        }
                    } catch (const HistoryCorruptionError&) {
                        throw;
                    } catch (const std::exception& error) {
                        throw HistoryCorruptionError(
                            "Cannot prepare selection slice for scene node '" + snapshot.name +
                            "': " + error.what());
                    }
                }

                if (existing) {
                    plan.nodes.push_back(PreparedRestoreNode{
                        .snapshot = &snapshot,
                        .parent_uuid = resolved_parent_uuid,
                        .order_index = item.order_index,
                        .desc = {},
                    });
                    continue;
                }

                const std::string restored_name =
                    lfs::core::makeUniqueNodeName(reserved_names, snapshot.name);
                if (restored_name.empty() || reserved_names.contains(restored_name)) {
                    throw HistoryCorruptionError(
                        "Cannot restore scene node '" + snapshot.name + "': display name is not insertable");
                }
                reserved_names.insert(restored_name);

                lfs::core::Scene::RestoreNodeDesc desc;
                desc.uuid = snapshot.uuid;
                desc.preferred_id = desired.preserve_node_ids ? snapshot.id : lfs::core::NULL_NODE;
                desc.type = snapshot.type;
                desc.name = restored_name;
                desc.gaussian_count = snapshot.gaussian_count;
                desc.payload_hydration = snapshot.payload_hydration;

                try {
                    switch (snapshot.type) {
                    case lfs::core::NodeType::SPLAT:
                        if (const auto* model = snapshotSplatModel(snapshot)) {
                            auto allocator = makeViewerSplatTensorAllocator();
                            desc.model = cloneRendererReadySplatData(snapshot, *model, allocator);
                            if (allocator) {
                                plan.combined_model_allocator = std::move(allocator);
                            }
                        }
                        break;
                    case lfs::core::NodeType::POINTCLOUD:
                        if (!snapshot.point_cloud &&
                            snapshot.payload_hydration != lfs::core::PayloadHydrationState::Unloaded) {
                            throw HistoryCorruptionError(
                                "Cannot restore point-cloud node '" + snapshot.name + "': payload is missing");
                        }
                        if (snapshot.point_cloud) {
                            desc.point_cloud = clonePointCloud(*snapshot.point_cloud);
                        }
                        break;
                    case lfs::core::NodeType::COLLISION:
                        desc.collision = snapshot.collision;
                        break;
                    case lfs::core::NodeType::MESH:
                        if (!snapshot.mesh &&
                            snapshot.payload_hydration != lfs::core::PayloadHydrationState::Unloaded) {
                            throw HistoryCorruptionError(
                                "Cannot restore mesh node '" + snapshot.name + "': payload is missing");
                        }
                        if (snapshot.mesh) {
                            desc.mesh = cloneMeshData(*snapshot.mesh);
                        }
                        break;
                    case lfs::core::NodeType::CROPBOX:
                        if (!snapshot.cropbox) {
                            throw HistoryCorruptionError(
                                "Cannot restore crop-box node '" + snapshot.name + "': payload is missing");
                        }
                        desc.cropbox = std::make_unique<lfs::core::CropBoxData>(*snapshot.cropbox);
                        break;
                    case lfs::core::NodeType::ELLIPSOID:
                        if (!snapshot.ellipsoid) {
                            throw HistoryCorruptionError(
                                "Cannot restore ellipsoid node '" + snapshot.name + "': payload is missing");
                        }
                        desc.ellipsoid = std::make_unique<lfs::core::EllipsoidData>(*snapshot.ellipsoid);
                        break;
                    case lfs::core::NodeType::CROP_POLYGON:
                        if (!snapshot.crop_polygon) {
                            throw HistoryCorruptionError(
                                "Cannot restore crop polygon node '" + snapshot.name + "': payload is missing");
                        }
                        desc.crop_polygon = std::make_unique<lfs::core::CropPolygonData>(*snapshot.crop_polygon);
                        break;
                    case lfs::core::NodeType::CAMERA:
                        if (!snapshot.camera) {
                            throw HistoryCorruptionError(
                                "Cannot restore camera node '" + snapshot.name + "': payload is missing");
                        }
                        desc.camera = restoreCamera(*snapshot.camera);
                        break;
                    case lfs::core::NodeType::KEYFRAME:
                        if (!snapshot.keyframe) {
                            throw HistoryCorruptionError(
                                "Cannot restore keyframe node '" + snapshot.name + "': payload is missing");
                        }
                        desc.keyframe = std::make_unique<lfs::core::KeyframeData>(*snapshot.keyframe);
                        break;
                    case lfs::core::NodeType::GROUP:
                    case lfs::core::NodeType::DATASET:
                    case lfs::core::NodeType::CAMERA_GROUP:
                    case lfs::core::NodeType::IMAGE_GROUP:
                    case lfs::core::NodeType::IMAGE:
                    case lfs::core::NodeType::KEYFRAME_GROUP:
                    case lfs::core::NodeType::PLY_SEQUENCE:
                        break;
                    }
                } catch (const HistoryCorruptionError&) {
                    throw;
                } catch (const std::exception& error) {
                    throw HistoryCorruptionError(
                        "Cannot prepare payload for scene node '" + snapshot.name + "': " + error.what());
                }

                available_uuids.insert(snapshot.uuid);
                plan.nodes.push_back(PreparedRestoreNode{
                    .snapshot = &snapshot,
                    .parent_uuid = resolved_parent_uuid,
                    .order_index = item.order_index,
                    .desc = std::move(desc),
                });
            }

            if (desired.context && !desired.context->training_model_uuid.is_nil() &&
                !available_uuids.contains(desired.context->training_model_uuid)) {
                throw HistoryCorruptionError(
                    "Cannot restore scene context: training-model UUID " +
                    desired.context->training_model_uuid.to_string() + " is not resolvable");
            }
            if (desired.context && desired.context->training_model_uuid.is_nil() &&
                !desired.context->training_model_node_name.empty()) {
                throw HistoryCorruptionError(
                    "Cannot restore scene context: training-model label is present without a UUID");
            }

            return plan;
        }

        std::vector<lfs::core::NodeId> removalRoots(
            const lfs::core::Scene& scene,
            const std::unordered_set<lfs::core::Uuid>& uuids_to_remove) {
            std::vector<lfs::core::NodeId> result;
            for (const auto* node : scene.getNodes()) {
                if (!node || !uuids_to_remove.contains(node->uuid)) {
                    continue;
                }

                bool covered_by_ancestor = false;
                for (auto parent_id = node->parent_id; parent_id != lfs::core::NULL_NODE;) {
                    const auto* parent = scene.getNodeById(parent_id);
                    if (!parent) {
                        break;
                    }
                    if (uuids_to_remove.contains(parent->uuid)) {
                        covered_by_ancestor = true;
                        break;
                    }
                    parent_id = parent->parent_id;
                }
                if (!covered_by_ancestor) {
                    result.push_back(node->id);
                }
            }
            return result;
        }

        bool snapshotTreeHasCamera(const SceneGraphNodeSnapshot& node) {
            if (node.type == lfs::core::NodeType::CAMERA || node.camera.has_value()) {
                return true;
            }
            for (const auto& child : node.children) {
                if (snapshotTreeHasCamera(child)) {
                    return true;
                }
            }
            return false;
        }

        bool stateHasCamera(const SceneGraphStateSnapshot& state) {
            for (const auto& root : state.roots) {
                if (snapshotTreeHasCamera(root)) {
                    return true;
                }
            }
            return false;
        }

        size_t estimateSnapshotBytes(const SceneGraphNodeSnapshot& snapshot) {
            size_t total = 0;
            if (snapshot.selection_slice) {
                total += tensorBytes(*snapshot.selection_slice);
            }
            if (snapshot.deleted_mask_override) {
                total += tensorBytes(*snapshot.deleted_mask_override);
            } else if (const auto* model = snapshotSplatModel(snapshot)) {
                total += tensorBytes(model->means_raw());
                total += tensorBytes(model->sh0_raw());
                total += tensorBytes(model->shN_raw());
                total += tensorBytes(model->scaling_raw());
                total += tensorBytes(model->rotation_raw());
                total += tensorBytes(model->opacity_raw());
                total += tensorBytes(model->deleted());
                total += tensorBytes(model->_densification_info);
            }
            if (snapshot.point_cloud) {
                total += tensorBytes(snapshot.point_cloud->means);
                total += tensorBytes(snapshot.point_cloud->colors);
                total += tensorBytes(snapshot.point_cloud->normals);
                total += tensorBytes(snapshot.point_cloud->sh0);
                total += tensorBytes(snapshot.point_cloud->shN);
                total += tensorBytes(snapshot.point_cloud->opacity);
                total += tensorBytes(snapshot.point_cloud->scaling);
                total += tensorBytes(snapshot.point_cloud->rotation);
            }
            if (snapshot.collision)
                total += snapshot.collision->words.size() * sizeof(uint32_t);
            if (snapshot.mesh) {
                total += tensorBytes(snapshot.mesh->vertices);
                total += tensorBytes(snapshot.mesh->normals);
                total += tensorBytes(snapshot.mesh->tangents);
                total += tensorBytes(snapshot.mesh->texcoords);
                total += tensorBytes(snapshot.mesh->colors);
                total += tensorBytes(snapshot.mesh->indices);
            }
            if (snapshot.cropbox) {
                total += sizeof(*snapshot.cropbox);
            }
            if (snapshot.ellipsoid) {
                total += sizeof(*snapshot.ellipsoid);
            }
            if (snapshot.crop_polygon) {
                total += sizeof(*snapshot.crop_polygon) +
                         snapshot.crop_polygon->vertices.size() * sizeof(glm::vec2);
            }
            if (snapshot.keyframe) {
                total += sizeof(*snapshot.keyframe);
            }
            if (snapshot.camera) {
                total += tensorBytes(snapshot.camera->R);
                total += tensorBytes(snapshot.camera->T);
                total += tensorBytes(snapshot.camera->radial_distortion);
                total += tensorBytes(snapshot.camera->tangential_distortion);
                if (snapshot.camera->mask_asset)
                    total += snapshot.camera->mask_asset->bytes;
            }
            for (const auto& child : snapshot.children) {
                total += estimateSnapshotBytes(child);
            }
            return total;
        }

        UndoMemoryBreakdown snapshotMemoryBreakdown(const SceneGraphNodeSnapshot& snapshot) {
            UndoMemoryBreakdown total;
            total.cpu_bytes += sizeof(snapshot.uuid) + sizeof(snapshot.parent_uuid) +
                               snapshot.name.size() + snapshot.parent_name.size() + sizeof(snapshot.local_transform) +
                               sizeof(snapshot.visible) + sizeof(snapshot.locked) +
                               sizeof(snapshot.training_enabled) + sizeof(snapshot.payload_diverged) +
                               sizeof(snapshot.gaussian_count) +
                               sizeof(snapshot.centroid);
            if (snapshot.source_path) {
                total.cpu_bytes += snapshot.source_path->native().size();
            }
            if (snapshot.selection_slice) {
                total += tensorMemory(*snapshot.selection_slice);
            }
            if (snapshot.deleted_mask_override) {
                total += tensorMemory(*snapshot.deleted_mask_override);
            } else if (const auto* model = snapshotSplatModel(snapshot)) {
                total += estimateSplatDataMemory(*model);
            }
            if (snapshot.point_cloud) {
                total += estimatePointCloudMemory(*snapshot.point_cloud);
            }
            if (snapshot.collision)
                total.cpu_bytes += snapshot.collision->words.size() * sizeof(uint32_t);
            if (snapshot.mesh) {
                total += estimateMeshMemory(*snapshot.mesh);
            }
            if (snapshot.cropbox) {
                total.cpu_bytes += sizeof(*snapshot.cropbox);
            }
            if (snapshot.ellipsoid) {
                total.cpu_bytes += sizeof(*snapshot.ellipsoid);
            }
            if (snapshot.crop_polygon) {
                total.cpu_bytes += sizeof(*snapshot.crop_polygon) +
                                   snapshot.crop_polygon->vertices.size() * sizeof(glm::vec2);
            }
            if (snapshot.keyframe) {
                total.cpu_bytes += sizeof(*snapshot.keyframe);
            }
            if (snapshot.camera) {
                total += estimateCameraMemory(*snapshot.camera);
            }
            for (const auto& child : snapshot.children) {
                total += snapshotMemoryBreakdown(child);
            }
            return total;
        }

        void offloadSnapshot(SceneGraphNodeSnapshot& snapshot) {
            if (snapshot.selection_slice) {
                offloadTensor(*snapshot.selection_slice);
            }
            if (snapshot.model) {
                offloadSplatData(*snapshot.model);
            }
            if (snapshot.point_cloud) {
                offloadPointCloud(*snapshot.point_cloud);
            }
            if (snapshot.mesh) {
                offloadMesh(*snapshot.mesh);
            }
            if (snapshot.camera) {
                offloadCamera(*snapshot.camera);
            }
            for (auto& child : snapshot.children) {
                offloadSnapshot(child);
            }
        }

        void restoreSnapshot(SceneGraphNodeSnapshot& snapshot) {
            if (snapshot.selection_slice) {
                restoreTensorToDevice(*snapshot.selection_slice, snapshot.selection_slice_device);
            }
            if (snapshot.model) {
                restoreSplatDataToDevice(*snapshot.model, snapshot.payload_device);
            }
            if (snapshot.point_cloud) {
                restorePointCloudToDevice(*snapshot.point_cloud, snapshot.payload_device);
            }
            if (snapshot.mesh) {
                restoreMeshToDevice(*snapshot.mesh, snapshot.payload_device);
            }
            if (snapshot.camera) {
                restoreCameraToDevice(*snapshot.camera);
            }
            for (auto& child : snapshot.children) {
                restoreSnapshot(child);
            }
        }

        size_t estimateMetadataBytes(const SceneGraphNodeMetadataSnapshot& snapshot) {
            size_t total = sizeof(snapshot.uuid) + sizeof(snapshot.parent_uuid) +
                           snapshot.name.size() + snapshot.parent_name.size();
            if (snapshot.source_path) {
                total += snapshot.source_path->native().size();
            }
            total += sizeof(snapshot.local_transform) + sizeof(bool) * 4;
            return total;
        }

        void emitRemovedEvents(const SceneGraphNodeSnapshot& snapshot) {
            for (const auto& child : snapshot.children) {
                emitRemovedEvents(child);
            }
            PLYRemoved{
                .name = snapshot.name,
                .uuid = snapshot.uuid,
                .children_kept = false,
                .parent_of_removed = {},
                .from_history = true,
            }
                .emit();
        }

        void emitAddedEvents(const SceneManager& scene_manager, const SceneGraphNodeSnapshot& snapshot,
                             const size_t total_gaussians) {
            if (const auto* node = scene_manager.getScene().getNodeByUuid(snapshot.uuid)) {
                std::string parent_name;
                if (node->parent_id != lfs::core::NULL_NODE) {
                    if (const auto* parent = scene_manager.getScene().getNodeById(node->parent_id)) {
                        parent_name = parent->name;
                    }
                }
                PLYAdded{
                    .name = node->name,
                    .uuid = node->uuid,
                    .node_gaussians = node->gaussian_count.load(std::memory_order_acquire),
                    .total_gaussians = total_gaussians,
                    .is_visible = node->visible,
                    .parent_name = parent_name,
                    .is_group = node->type == lfs::core::NodeType::GROUP ||
                                node->type == lfs::core::NodeType::PLY_SEQUENCE,
                    .node_type = static_cast<int>(node->type),
                    .from_history = true}
                    .emit();
            }
            for (const auto& child : snapshot.children) {
                emitAddedEvents(scene_manager, child, total_gaussians);
            }
        }

        void restorePreparedPayload(lfs::core::Scene& scene,
                                    lfs::core::SceneNode& node,
                                    const SceneGraphNodeSnapshot& snapshot) {
            switch (snapshot.type) {
            case lfs::core::NodeType::SPLAT:
                if (const auto* model = snapshotSplatModel(snapshot)) {
                    auto allocator = makeViewerSplatTensorAllocator();
                    auto restored_model = cloneRendererReadySplatData(snapshot, *model, allocator);
                    if (allocator) {
                        scene.setCombinedModelAllocator(std::move(allocator));
                    }
                    scene.replaceNodeModel(node.name, std::move(restored_model));
                }
                break;
            case lfs::core::NodeType::POINTCLOUD:
                if (snapshot.point_cloud) {
                    node.point_cloud = clonePointCloud(*snapshot.point_cloud);
                    scene.notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
                }
                break;
            case lfs::core::NodeType::COLLISION:
                node.collision = snapshot.collision;
                scene.notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
                break;
            case lfs::core::NodeType::MESH:
                if (snapshot.mesh) {
                    node.mesh = cloneMeshData(*snapshot.mesh);
                    scene.notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
                }
                break;
            // Crop volumes are scene-graph state and leave the splat payload clean.
            case lfs::core::NodeType::CROPBOX:
                if (snapshot.cropbox) {
                    node.cropbox = std::make_unique<lfs::core::CropBoxData>(*snapshot.cropbox);
                    scene.notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
                }
                break;
            case lfs::core::NodeType::ELLIPSOID:
                if (snapshot.ellipsoid) {
                    node.ellipsoid = std::make_unique<lfs::core::EllipsoidData>(*snapshot.ellipsoid);
                    scene.notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
                }
                break;
            case lfs::core::NodeType::CROP_POLYGON:
                if (snapshot.crop_polygon) {
                    node.crop_polygon = std::make_unique<lfs::core::CropPolygonData>(*snapshot.crop_polygon);
                    scene.notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
                }
                break;
            case lfs::core::NodeType::CAMERA:
                if (snapshot.camera) {
                    const std::optional<int> previous_uid =
                        node.camera ? std::optional<int>(node.camera->uid()) : std::nullopt;
                    node.camera = restoreCamera(*snapshot.camera);
                    node.camera_uid = node.camera->uid();
                    scene.syncCameraUidIndex(node.id, previous_uid);
                    node.image_path = lfs::core::path_to_utf8(node.camera->image_path());
                    node.mask_path = lfs::core::path_to_utf8(node.camera->mask_path());
                    node.depth_path = lfs::core::path_to_utf8(node.camera->depth_path());
                }
                break;
            case lfs::core::NodeType::KEYFRAME:
                if (snapshot.keyframe) {
                    node.keyframe = std::make_unique<lfs::core::KeyframeData>(*snapshot.keyframe);
                }
                break;
            case lfs::core::NodeType::GROUP:
            case lfs::core::NodeType::DATASET:
            case lfs::core::NodeType::CAMERA_GROUP:
            case lfs::core::NodeType::IMAGE_GROUP:
            case lfs::core::NodeType::IMAGE:
            case lfs::core::NodeType::KEYFRAME_GROUP:
            case lfs::core::NodeType::PLY_SEQUENCE:
                break;
            }
        }

        void restorePreparedNode(SceneManager& scene_manager, PreparedRestoreNode& prepared,
                                 const bool preserve_stream_frame_visibility) {
            auto& scene = scene_manager.getScene();
            const auto& snapshot = *prepared.snapshot;
            lfs::core::NodeId desired_parent = lfs::core::NULL_NODE;
            if (!prepared.parent_uuid.is_nil()) {
                desired_parent = scene.getNodeIdByUuid(prepared.parent_uuid);
                if (desired_parent == lfs::core::NULL_NODE) {
                    throw HistoryCorruptionError(
                        "Prevalidated parent UUID disappeared while restoring node '" + snapshot.name + "'");
                }
            }

            if (auto* existing = scene.getNodeByUuid(snapshot.uuid)) {
                const auto* stream_parent = scene.getNodeById(desired_parent);
                const bool preserve_visibility = preserve_stream_frame_visibility &&
                                                 existing->type == lfs::core::NodeType::SPLAT &&
                                                 existing->type == snapshot.type &&
                                                 existing->parent_id == desired_parent &&
                                                 stream_parent && stream_parent->type == lfs::core::NodeType::PLY_SEQUENCE;
                if (existing->type != snapshot.type) {
                    const std::optional<int> previous_uid =
                        (existing->type == lfs::core::NodeType::CAMERA && existing->camera)
                            ? std::optional<int>(existing->camera->uid())
                            : std::nullopt;
                    existing->type = snapshot.type;
                    existing->model.reset();
                    existing->point_cloud.reset();
                    existing->mesh.reset();
                    existing->cropbox.reset();
                    existing->ellipsoid.reset();
                    existing->crop_polygon.reset();
                    existing->camera.reset();
                    existing->keyframe.reset();
                    existing->camera_uid = -1;
                    if (previous_uid.has_value()) {
                        scene.syncCameraUidIndex(existing->id, previous_uid);
                    }
                    existing->image_path.clear();
                    existing->mask_path.clear();
                    existing->depth_path.clear();
                }
                if (existing->parent_id != desired_parent) {
                    const auto* destination = scene.getNodeById(desired_parent);
                    if (destination && !lfs::core::isSceneNodeParentCompatible(destination->type, snapshot.type)) {
                        throw HistoryCorruptionError("Cannot restore parent for scene node '" + snapshot.name + "'");
                    }
                    for (const auto* ancestor = destination; ancestor; ancestor = scene.getNodeById(ancestor->parent_id)) {
                        if (ancestor->id == existing->id)
                            throw HistoryCorruptionError("Cannot restore cyclic parentage for scene node '" + snapshot.name + "'");
                    }
                    // History owns the destination local pose; replay must not invert
                    // a possibly singular parent transform to recompute it.
                    if (auto* parent = scene.getNodeById(existing->parent_id))
                        std::erase(parent->children, existing->id);
                    existing->parent_id = desired_parent;
                    if (auto* parent = scene.getNodeById(desired_parent))
                        parent->children.push_back(existing->id);
                    scene.notifyMutation(lfs::core::Scene::MutationType::NODE_REPARENTED);
                }

                existing->local_transform.setQuiet(snapshot.local_transform);
                if (!preserve_visibility)
                    existing->visible.setQuiet(snapshot.visible);
                existing->locked.setQuiet(snapshot.locked);
                existing->training_enabled = snapshot.training_enabled;
                existing->payload_diverged = snapshot.payload_diverged;
                existing->point_cloud_source = snapshot.point_cloud_source;
                existing->transient = snapshot.transient;
                existing->gaussian_count.store(snapshot.gaussian_count, std::memory_order_release);
                existing->centroid = snapshot.centroid;
                existing->transform_dirty = true;
                restorePreparedPayload(scene, *existing, snapshot);
                restorePlyPathForSnapshot(scene_manager, snapshot.uuid, snapshot.source_path);
                return;
            }

            prepared.desc.parent = desired_parent;

            const std::string restored_name = prepared.desc.name;
            const lfs::core::NodeId node_id = scene.restoreNodeWithUuid(std::move(prepared.desc));
            if (node_id == lfs::core::NULL_NODE) {
                throw HistoryCorruptionError(
                    "Prevalidated insert failed while restoring scene node '" + snapshot.name + "'");
            }

            auto* restored = scene.getNodeById(node_id);
            assert(restored);
            assert(restored->uuid == snapshot.uuid);
            restored->local_transform.setQuiet(snapshot.local_transform);
            restored->visible.setQuiet(snapshot.visible);
            restored->locked.setQuiet(snapshot.locked);
            restored->training_enabled = snapshot.training_enabled;
            restored->payload_diverged = snapshot.payload_diverged;
            restored->point_cloud_source = snapshot.point_cloud_source;
            restored->transient = snapshot.transient;
            restored->gaussian_count.store(snapshot.gaussian_count, std::memory_order_release);
            restored->centroid = snapshot.centroid;
            restored->transform_dirty = true;

            if (snapshot.source_path) {
                scene_manager.setPlyPath(restored->uuid, *snapshot.source_path);
            }

            if (restored_name != snapshot.name) {
                LOG_WARN("Restored node '{}' as '{}' because its display label was already in use",
                         snapshot.name,
                         restored_name);
            }
        }

        void restoreSnapshotOrder(lfs::core::Scene& scene,
                                  const SceneGraphStateSnapshot& desired) {
            const auto moveForRestore = [&](const lfs::core::Uuid& uuid,
                                            const lfs::core::NodeId parent_id,
                                            const int order_index) {
                auto* node = scene.getNodeByUuid(uuid);
                if (!node) {
                    throw HistoryCorruptionError(
                        "Cannot restore order for missing scene node " + uuid.to_string());
                }

                // moveNode searches the siblings; a node that is in place already needs no search.
                if (const auto* parent = scene.getNodeById(parent_id);
                    parent && node->parent_id == parent_id && order_index >= 0 &&
                    static_cast<size_t>(order_index) < parent->children.size() &&
                    parent->children[static_cast<size_t>(order_index)] == node->id) {
                    // moveNode refreshes this too, and a node left dirty would hide later moves from its children.
                    (void)scene.getWorldTransform(node->id);
                    return;
                }

                const bool was_locked = node->locked;
                node->locked.setQuiet(false);
                (void)scene.moveNode(node->id, parent_id, order_index);
                node = scene.getNodeByUuid(uuid);
                if (node) {
                    node->locked.setQuiet(was_locked);
                }
                if (!node || node->parent_id != parent_id) {
                    throw HistoryCorruptionError(
                        "Failed to restore order for scene node " + uuid.to_string());
                }
            };

            const auto restoreChildren = [&](const auto& self,
                                             const SceneGraphNodeSnapshot& snapshot) -> void {
                const auto* parent = scene.getNodeByUuid(snapshot.uuid);
                if (!parent) {
                    throw HistoryCorruptionError(
                        "Cannot restore children for missing scene node " + snapshot.uuid.to_string());
                }
                for (size_t i = 0; i < snapshot.children.size(); ++i) {
                    const auto& child = snapshot.children[i];
                    moveForRestore(child.uuid, parent->id,
                                   desired.scoped_topology && child.order_index >= 0
                                       ? child.order_index
                                       : static_cast<int>(i));
                }
                for (const auto& child : snapshot.children) {
                    self(self, child);
                }
            };

            if (desired.complete_root_order) {
                // Complete root snapshots record positions in the global root
                // list. Apply those absolute positions after all nodes exist,
                // so fresh IDs cannot make an older entry rotate the roots.
                for (size_t i = 0; i < desired.roots.size(); ++i) {
                    const auto& root = desired.roots[i];
                    const auto parent_id = root.parent_uuid.is_nil()
                                               ? lfs::core::NULL_NODE
                                               : scene.getNodeIdByUuid(root.parent_uuid);
                    if (!root.parent_uuid.is_nil() && parent_id == lfs::core::NULL_NODE) {
                        throw HistoryCorruptionError(
                            "Cannot restore order for missing parent " + root.parent_uuid.to_string());
                    }
                    moveForRestore(root.uuid,
                                   parent_id,
                                   root.order_index >= 0 ? root.order_index : static_cast<int>(i));
                }
            }
            for (const auto& root : desired.roots) {
                restoreChildren(restoreChildren, root);
            }
        }

        void restoreNodeSelection(SceneManager& scene_manager,
                                  const std::vector<std::string>& selected_node_names) {
            scene_manager.clearSelection();
            if (selected_node_names.size() == 1) {
                scene_manager.selectNode(selected_node_names.front());
                return;
            }
            if (!selected_node_names.empty()) {
                scene_manager.selectNodes(selected_node_names);
            }
        }

        void restoreNodeSelection(SceneManager& scene_manager,
                                  const std::vector<lfs::core::Uuid>& selected_node_uuids) {
            std::vector<lfs::core::NodeId> selected_node_ids;
            selected_node_ids.reserve(selected_node_uuids.size());
            for (const auto& uuid : selected_node_uuids) {
                if (uuid.is_nil())
                    continue;
                const auto id = scene_manager.getScene().getNodeIdByUuid(uuid);
                if (id != lfs::core::NULL_NODE) {
                    selected_node_ids.push_back(id);
                }
            }

            scene_manager.clearSelection();
            if (selected_node_ids.size() == 1) {
                scene_manager.selectNode(selected_node_ids.front());
            } else if (!selected_node_ids.empty()) {
                scene_manager.selectNodesById(selected_node_ids);
            }
        }

        [[nodiscard]] SceneTopologyProof captureTopologyProof(
            const lfs::core::Scene& scene,
            const SceneGraphStateSnapshot* scope = nullptr,
            const bool ignore_stream_residency = false) {
            SceneTopologyProof proof;
            proof.scoped = scope && scope->scoped_topology;
            proof.ignore_stream_residency = ignore_stream_residency ||
                                            (scope && scope->preserve_stream_frame_visibility);
            proof.training_model_uuid =
                documentTrainingModelUuid(scene);
            proof.consolidated =
                scene.isConsolidated();
            proof.consolidated_extent =
                scene.getTotalGaussianCount();

            const auto nodes = scene.getNodes();
            std::unordered_set<lfs::core::Uuid> scoped_uuids;
            if (proof.scoped) {
                std::vector<const SceneGraphNodeSnapshot*> ordered_roots;
                ordered_roots.reserve(scope->roots.size());
                for (const auto& root : scope->roots) {
                    collectSnapshotUuids(root, scoped_uuids);
                    ordered_roots.push_back(&root);
                }
                // Root IDs may arrive in selection or traversal order. The proof
                // compares each sibling group in its recorded scene order.
                std::ranges::stable_sort(ordered_roots, {}, &SceneGraphNodeSnapshot::order_index);
                for (const auto* root : ordered_roots)
                    proof.roots.push_back(root->uuid);
            } else {
                proof.roots.reserve(scene.getRootNodes().size());
                for (const auto root_id : scene.getRootNodes()) {
                    if (const auto* root = scene.getNodeById(root_id);
                        root && !root->transient && !isSequencerProjectionNode(root->type)) {
                        proof.roots.push_back(root->uuid);
                    }
                }
            }
            proof.nodes.reserve(proof.scoped ? scoped_uuids.size() : nodes.size());
            for (const auto* node : nodes) {
                if (node && isTransientSubtree(scene, *node)) {
                    if (node->type == lfs::core::NodeType::SPLAT && scene.isNodeEffectivelyVisible(node->id)) {
                        proof.consolidated_extent -= std::min(
                            proof.consolidated_extent,
                            node->gaussian_count.load(std::memory_order_acquire));
                    }
                    continue;
                }
                if (!node || (proof.scoped ? !scoped_uuids.contains(node->uuid)
                                           : isSequencerProjectionNode(node->type))) {
                    continue;
                }
                SceneTopologyNodeProof item{
                    .uuid = node->uuid,
                    .parent_uuid = {},
                    .type = node->type,
                    .primary_extent = 0,
                    .secondary_extent = 0,
                    .children = {},
                };
                const auto* parent = scene.getNodeById(node->parent_id);
                if (parent)
                    item.parent_uuid = parent->uuid;

                switch (node->type) {
                case lfs::core::NodeType::SPLAT:
                    if (parent && parent->type == lfs::core::NodeType::PLY_SEQUENCE) {
                        // Which frame is on screen is transport state. Edited payload
                        // extents still participate in the per-node proof.
                        if (proof.ignore_stream_residency && scene.isNodeEffectivelyVisible(node->id)) {
                            proof.consolidated_extent -= std::min(
                                proof.consolidated_extent, node->gaussian_count.load(std::memory_order_acquire));
                        }
                        if ((proof.scoped || proof.ignore_stream_residency) && !node->payload_diverged)
                            break;
                    }
                    item.primary_extent =
                        node->model
                            ? static_cast<std::size_t>(
                                  node->model->size())
                            : node->gaussian_count.load(
                                  std::memory_order_relaxed);
                    break;
                case lfs::core::NodeType::POINTCLOUD:
                    item.primary_extent =
                        node->point_cloud
                            ? static_cast<std::size_t>(
                                  node->point_cloud->size())
                            : node->gaussian_count.load(
                                  std::memory_order_relaxed);
                    break;
                case lfs::core::NodeType::MESH:
                    if (node->mesh) {
                        item.primary_extent =
                            static_cast<std::size_t>(
                                node->mesh
                                    ->vertex_count());
                        item.secondary_extent =
                            static_cast<std::size_t>(
                                node->mesh
                                    ->face_count());
                    }
                    break;
                default:
                    break;
                }

                item.children.reserve(
                    node->children.size());
                for (const auto child_id :
                     node->children) {
                    if (const auto* child =
                            scene.getNodeById(
                                child_id);
                        child && !child->transient) {
                        if (proof.scoped ? scoped_uuids.contains(child->uuid)
                                         : !isSequencerProjectionNode(child->type)) {
                            item.children.push_back(child->uuid);
                        }
                    }
                }
                proof.nodes.push_back(
                    std::move(item));
            }

            std::ranges::sort(
                proof.nodes,
                [](const auto& lhs,
                   const auto& rhs) {
                    return std::lexicographical_compare(
                        lhs.uuid.bytes.begin(),
                        lhs.uuid.bytes.end(),
                        rhs.uuid.bytes.begin(),
                        rhs.uuid.bytes.end());
                });
            return proof;
        }

        void stripPayloadExtents(SceneTopologyProof& proof) {
            for (auto& node : proof.nodes) {
                node.primary_extent = 0;
                node.secondary_extent = 0;
            }
            proof.consolidated_extent = 0;
        }

        enum class TopologyProofDepth : uint8_t {
            Payload,
            NodeLevel,
        };

        const void* payloadStorageIdentity(const lfs::core::SceneNode& node) noexcept {
            switch (node.type) {
            case lfs::core::NodeType::SPLAT:
                return node.model.get();
            case lfs::core::NodeType::POINTCLOUD:
                return node.point_cloud.get();
            case lfs::core::NodeType::MESH:
                return node.mesh.get();
            default:
                return nullptr;
            }
        }

        void requireTopologyProof(
            const lfs::core::Scene& scene,
            const SceneTopologyProof& recorded,
            const std::string_view entry_name,
            const SceneTopologyProof* allowed_compound_transition = nullptr,
            const TopologyProofDepth depth = TopologyProofDepth::Payload,
            const std::unordered_map<lfs::core::Uuid, PendingHydratedPayload>* hydrated_nodes = nullptr) {
            SceneTopologyProof current =
                captureTopologyProof(scene, nullptr, recorded.scoped || recorded.ignore_stream_residency);
            if (hydrated_nodes) {
                for (auto& actual : current.nodes) {
                    const auto pending = hydrated_nodes->find(actual.uuid);
                    if (pending == hydrated_nodes->end()) {
                        continue;
                    }
                    const auto* live = scene.getNodeByUuid(actual.uuid);
                    if (!live || live->payload_hydration != lfs::core::PayloadHydrationState::Loaded ||
                        live->payload_diverged != pending->second.payload_diverged ||
                        !pending->second.storage_identity) {
                        continue;
                    }
                    if (payloadStorageIdentity(*live) != pending->second.storage_identity) {
                        throw std::runtime_error(
                            "Cannot redo scene history after a deferred payload was replaced");
                    }
                    const bool has_payload =
                        (live->type == lfs::core::NodeType::SPLAT && live->model) ||
                        (live->type == lfs::core::NodeType::POINTCLOUD && live->point_cloud) ||
                        (live->type == lfs::core::NodeType::MESH && live->mesh);
                    if (!has_payload) {
                        continue;
                    }
                    const auto expected = std::ranges::find_if(
                        recorded.nodes, [&](const auto& node) {
                            return node.uuid == actual.uuid && node.type == actual.type;
                        });
                    if (expected != recorded.nodes.end()) {
                        if (live->type == lfs::core::NodeType::SPLAT &&
                            scene.isNodeEffectivelyVisible(live->id)) {
                            if (actual.primary_extent >= expected->primary_extent) {
                                const auto added =
                                    actual.primary_extent - expected->primary_extent;
                                if (current.consolidated_extent >= added) {
                                    current.consolidated_extent -= added;
                                }
                            } else {
                                const auto removed =
                                    expected->primary_extent - actual.primary_extent;
                                if (current.consolidated_extent <=
                                    std::numeric_limits<std::size_t>::max() - removed) {
                                    current.consolidated_extent += removed;
                                }
                            }
                        }
                        actual.primary_extent = expected->primary_extent;
                        actual.secondary_extent = expected->secondary_extent;
                    }
                }
            }
            SceneTopologyProof node_level_expected;
            if (depth == TopologyProofDepth::NodeLevel) {
                assert(!allowed_compound_transition &&
                       "node-level proofs do not support compound topology transitions");
                node_level_expected = recorded;
                stripPayloadExtents(node_level_expected);
                stripPayloadExtents(current);
            }
            const SceneTopologyProof& expected =
                depth == TopologyProofDepth::NodeLevel ? node_level_expected : recorded;
            if (current == expected ||
                (allowed_compound_transition &&
                 current == *allowed_compound_transition)) {
                return;
            }

            const auto uuid_text = [](const lfs::core::Uuid& uuid) {
                return uuid.is_nil() ? std::string("<root>") : uuid.to_string();
            };
            const auto list_text = [&](const std::vector<lfs::core::Uuid>& uuids) {
                std::string result = "[";
                for (size_t i = 0; i < uuids.size(); ++i) {
                    if (i > 0)
                        result += ", ";
                    result += uuid_text(uuids[i]);
                }
                result += ']';
                return result;
            };

            if (expected.scoped) {
                std::string difference;
                std::unordered_set<lfs::core::Uuid> expected_uuids;
                expected_uuids.reserve(expected.nodes.size());
                for (const auto& node : expected.nodes) {
                    expected_uuids.insert(node.uuid);
                }

                const auto current_node = [&](const lfs::core::Uuid& uuid) {
                    return std::ranges::find(current.nodes, uuid, &SceneTopologyNodeProof::uuid);
                };
                for (const auto& expected_node : expected.nodes) {
                    const auto current_it = current_node(expected_node.uuid);
                    if (current_it == current.nodes.end()) {
                        difference = "missing scoped node " + uuid_text(expected_node.uuid);
                        break;
                    }
                    if (expected_node.parent_uuid != current_it->parent_uuid) {
                        difference = "scoped parent mismatch for " + uuid_text(expected_node.uuid) +
                                     ": expected " + uuid_text(expected_node.parent_uuid) +
                                     ", actual " + uuid_text(current_it->parent_uuid);
                        break;
                    }
                    std::vector<lfs::core::Uuid> current_children;
                    for (const auto& child : current_it->children) {
                        if (expected_uuids.contains(child)) {
                            current_children.push_back(child);
                        }
                    }
                    if (expected_node.children != current_children) {
                        difference = "scoped child order mismatch for " + uuid_text(expected_node.uuid) +
                                     ": expected " + list_text(expected_node.children) +
                                     ", actual " + list_text(current_children);
                        break;
                    }
                    if (expected_node.type != current_it->type ||
                        expected_node.primary_extent != current_it->primary_extent ||
                        expected_node.secondary_extent != current_it->secondary_extent) {
                        difference = "scoped node payload/topology mismatch for " +
                                     uuid_text(expected_node.uuid);
                        break;
                    }
                }

                if (difference.empty()) {
                    std::vector<std::pair<lfs::core::Uuid, std::vector<lfs::core::Uuid>>> sibling_groups;
                    for (const auto& root_uuid : expected.roots) {
                        const auto root_it = current_node(root_uuid);
                        const auto parent_uuid = root_it == current.nodes.end()
                                                     ? lfs::core::Uuid{}
                                                     : root_it->parent_uuid;
                        const auto group_it = std::ranges::find(sibling_groups, parent_uuid,
                                                                [](const auto& group) { return group.first; });
                        if (group_it == sibling_groups.end()) {
                            sibling_groups.emplace_back(parent_uuid,
                                                        std::vector<lfs::core::Uuid>{root_uuid});
                        } else {
                            group_it->second.push_back(root_uuid);
                        }
                    }
                    for (const auto& [parent_uuid, expected_siblings] : sibling_groups) {
                        std::vector<lfs::core::Uuid> actual_siblings;
                        const auto sibling_ids = parent_uuid.is_nil()
                                                     ? scene.getRootNodes()
                                                     : (scene.getNodeIdByUuid(parent_uuid) == lfs::core::NULL_NODE
                                                            ? std::vector<lfs::core::NodeId>{}
                                                            : scene.getNodeByUuid(parent_uuid)->children);
                        for (const auto sibling_id : sibling_ids) {
                            const auto* sibling = scene.getNodeById(sibling_id);
                            if (sibling && std::ranges::find(expected_siblings, sibling->uuid) != expected_siblings.end()) {
                                actual_siblings.push_back(sibling->uuid);
                            }
                        }
                        if (expected_siblings != actual_siblings) {
                            difference = "scoped sibling order mismatch under " + uuid_text(parent_uuid) +
                                         ": expected " + list_text(expected_siblings) +
                                         ", actual " + list_text(actual_siblings);
                            break;
                        }
                    }
                }

                if (difference.empty()) {
                    return;
                }
                throw HistoryStaleEntryError(
                    "Cannot replay undo entry '" + std::string(entry_name) +
                    "' after scene topology changed (" + difference + ")");
            }

            std::string difference;
            const size_t root_count = std::min(expected.roots.size(), current.roots.size());
            for (size_t i = 0; i < root_count; ++i) {
                if (expected.roots[i] != current.roots[i]) {
                    difference = "root order mismatch at index " + std::to_string(i) + ": expected " +
                                 uuid_text(expected.roots[i]) + ", actual " + uuid_text(current.roots[i]);
                    break;
                }
            }
            if (difference.empty() && expected.roots.size() != current.roots.size()) {
                difference = "root order length mismatch: expected " + std::to_string(expected.roots.size()) +
                             ", actual " + std::to_string(current.roots.size()) +
                             "; expected roots=" + list_text(expected.roots) +
                             ", actual roots=" + list_text(current.roots);
            }

            if (difference.empty()) {
                const size_t node_count = std::min(expected.nodes.size(), current.nodes.size());
                for (size_t i = 0; i < node_count; ++i) {
                    const auto& expected_node = expected.nodes[i];
                    const auto& current_node = current.nodes[i];
                    if (expected_node.uuid != current_node.uuid) {
                        difference = "node order/set mismatch at index " + std::to_string(i) +
                                     ": expected " + uuid_text(expected_node.uuid) +
                                     ", actual " + uuid_text(current_node.uuid);
                        break;
                    }
                    if (expected_node.parent_uuid != current_node.parent_uuid) {
                        difference = "parent mismatch for " + uuid_text(expected_node.uuid) +
                                     ": expected " + uuid_text(expected_node.parent_uuid) +
                                     ", actual " + uuid_text(current_node.parent_uuid);
                        break;
                    }
                    if (expected_node.children != current_node.children) {
                        difference = "child order mismatch for " + uuid_text(expected_node.uuid) +
                                     ": expected " + list_text(expected_node.children) +
                                     ", actual " + list_text(current_node.children);
                        break;
                    }
                    if (expected_node.type != current_node.type ||
                        expected_node.primary_extent != current_node.primary_extent ||
                        expected_node.secondary_extent != current_node.secondary_extent) {
                        difference = "node payload/topology mismatch for " + uuid_text(expected_node.uuid);
                        break;
                    }
                }
                if (difference.empty() && expected.nodes.size() != current.nodes.size()) {
                    difference = "node count mismatch: expected " + std::to_string(expected.nodes.size()) +
                                 ", actual " + std::to_string(current.nodes.size());
                }
            }

            if (difference.empty() && expected.training_model_uuid != current.training_model_uuid) {
                difference = "training-model UUID mismatch: expected " +
                             uuid_text(expected.training_model_uuid) + ", actual " +
                             uuid_text(current.training_model_uuid);
            }
            if (difference.empty() && expected.consolidated != current.consolidated) {
                difference = "consolidation-state mismatch";
            }
            if (difference.empty() && expected.consolidated_extent != current.consolidated_extent) {
                difference = "consolidated extent mismatch: expected " +
                             std::to_string(expected.consolidated_extent) + ", actual " +
                             std::to_string(current.consolidated_extent);
            }
            if (difference.empty())
                difference = "unknown topology-proof mismatch";

            throw HistoryStaleEntryError(
                "Cannot replay undo entry '" +
                std::string(entry_name) +
                "' after scene topology changed (" + difference + ")");
        }
    } // namespace

    SceneGraphNodeSnapshot::SceneGraphNodeSnapshot() = default;

    SceneGraphNodeSnapshot::SceneGraphNodeSnapshot(const SceneGraphNodeSnapshot& other)
        : uuid(other.uuid),
          id(other.id),
          parent_uuid(other.parent_uuid),
          name(other.name),
          parent_name(other.parent_name),
          type(other.type),
          local_transform(other.local_transform),
          visible(other.visible),
          locked(other.locked),
          training_enabled(other.training_enabled),
          payload_diverged(other.payload_diverged),
          point_cloud_source(other.point_cloud_source),
          transient(other.transient),
          payload_hydration(other.payload_hydration),
          gaussian_count(other.gaussian_count),
          centroid(other.centroid),
          order_index(other.order_index),
          payload_device(other.payload_device),
          selection_slice_device(other.selection_slice_device),
          source_path(other.source_path),
          shared_model(other.shared_model),
          deleted_mask_override(other.deleted_mask_override),
          collision(other.collision),
          camera(other.camera),
          children(other.children) {
        if (other.selection_slice) {
            selection_slice = std::make_shared<lfs::core::Tensor>(other.selection_slice->clone());
        }
        if (other.model) {
            model = cloneSplatData(*other.model);
        }
        if (other.point_cloud) {
            point_cloud = clonePointCloud(*other.point_cloud);
        }
        if (other.mesh) {
            mesh = cloneMeshData(*other.mesh);
        }
        if (other.cropbox) {
            cropbox = std::make_unique<lfs::core::CropBoxData>(*other.cropbox);
        }
        if (other.ellipsoid) {
            ellipsoid = std::make_unique<lfs::core::EllipsoidData>(*other.ellipsoid);
        }
        if (other.crop_polygon) {
            crop_polygon = std::make_unique<lfs::core::CropPolygonData>(*other.crop_polygon);
        }
        if (other.keyframe) {
            keyframe = std::make_unique<lfs::core::KeyframeData>(*other.keyframe);
        }
    }

    SceneGraphNodeSnapshot::SceneGraphNodeSnapshot(SceneGraphNodeSnapshot&& other) noexcept = default;

    SceneGraphNodeSnapshot& SceneGraphNodeSnapshot::operator=(const SceneGraphNodeSnapshot& other) {
        if (this == &other) {
            return *this;
        }

        SceneGraphNodeSnapshot copy(other);
        *this = std::move(copy);
        return *this;
    }

    SceneGraphNodeSnapshot& SceneGraphNodeSnapshot::operator=(SceneGraphNodeSnapshot&& other) noexcept = default;

    SceneGraphNodeSnapshot::~SceneGraphNodeSnapshot() = default;

    UndoMemoryBreakdown TensorSwapStorage::memoryBreakdown() const {
        UndoMemoryBreakdown total;
        total += tensorMemory(indices);
        total += tensorMemory(stored_values);
        return total;
    }

    void TensorSwapStorage::offloadToCPU() {
        offloadTensor(indices);
        offloadTensor(stored_values);
    }

    void TensorSwapStorage::restoreToDevice() {
        restoreTensorToDevice(indices, device);
        restoreTensorToDevice(stored_values, device);
    }

    SceneSnapshot::SceneSnapshot(SceneManager& scene, std::string name)
        : scene_(scene),
          name_(std::move(name)),
          topology_before_(
              captureTopologyProof(
                  scene.getScene())),
          expected_topology_(topology_before_) {}

    void SceneSnapshot::setSelectionChangeHint(const bool changed, const bool prefer_dense_storage) {
        selection_change_known_ = true;
        selection_changed_ = changed;
        prefer_dense_selection_storage_ = prefer_dense_storage;
    }

    void SceneSnapshot::captureDeletedMasks(
        std::unordered_map<lfs::core::Uuid, TensorPresenceSnapshot>& target) {
        target.clear();

        for (const auto* node : scene_.getScene().getNodes()) {
            if (!node || !node->model) {
                continue;
            }

            TensorPresenceSnapshot snapshot;
            snapshot.total_size = node->model->size();
            snapshot.device = node->model->means_raw().device();
            snapshot.present = node->model->has_deleted_mask();
            if (snapshot.present) {
                snapshot.tensor = std::make_shared<lfs::core::Tensor>(node->model->deleted().clone());
            }
            target[node->uuid] = std::move(snapshot);
        }
    }

    void SceneSnapshot::captureSelection() {
        selection_before_ = scene_.getScene().captureSelectionState();
        selection_before_.mask = mapDocumentSelection(scene_.getScene(), selection_before_.mask, true);
        captured_ = captured_ | ModifiesFlag::SELECTION;
    }

    void SceneSnapshot::captureTransforms(const std::vector<std::string>& nodes) {
        for (const auto& node_name : nodes) {
            const auto* node = scene_.getScene().getNode(node_name);
            if (!node) {
                LOG_WARN("Cannot capture transform snapshot: node '{}' does not resolve", node_name);
                continue;
            }
            transforms_before_[node->uuid] = scene_.getScene().getNodeTransform(node->id);
        }
        captured_ = captured_ | ModifiesFlag::TRANSFORMS;
    }

    bool SceneSnapshot::captureTransformsBefore(const std::vector<std::string>& nodes,
                                                const std::vector<glm::mat4>& transforms) {
        if (nodes.size() != transforms.size()) {
            LOG_ERROR("Cannot capture transform snapshot: {} node names but {} transforms",
                      nodes.size(), transforms.size());
            return false;
        }
        std::vector<lfs::core::Uuid> uuids;
        uuids.reserve(nodes.size());
        for (const auto& node_name : nodes) {
            const auto* node = scene_.getScene().getNode(node_name);
            if (!node) {
                LOG_ERROR("Cannot capture transform snapshot: node '{}' does not resolve", node_name);
                return false;
            }
            uuids.push_back(node->uuid);
        }
        for (size_t i = 0; i < uuids.size(); ++i) {
            transforms_before_[uuids[i]] = transforms[i];
        }
        captured_ = captured_ | ModifiesFlag::TRANSFORMS;
        return true;
    }

    void SceneSnapshot::captureTopology() {
        captureDeletedMasks(deleted_masks_before_);
        payload_diverged_before_.clear();
        payload_diverged_after_.clear();
        for (const auto* node : scene_.getScene().getNodes()) {
            if (node) {
                payload_diverged_before_.emplace(node->uuid, node->payload_diverged);
            }
        }
        combined_deleted_before_.reset();
        combined_deleted_storage_ = {};
        if (scene_.getScene().isConsolidated()) {
            if (const auto* combined = scene_.getScene().getCombinedModel()) {
                TensorPresenceSnapshot snapshot;
                snapshot.total_size = combined->size();
                snapshot.device = combined->means_raw().device();
                snapshot.present = combined->has_deleted_mask();
                if (snapshot.present) {
                    snapshot.tensor =
                        std::make_shared<lfs::core::Tensor>(combined->deleted().clone());
                }
                combined_deleted_before_ = std::move(snapshot);
            }
        }
        captured_ = captured_ | ModifiesFlag::TOPOLOGY;
    }

    void SceneSnapshot::compactSelection(const std::shared_ptr<lfs::core::Tensor>& after_mask) {
        if (!after_mask) {
            selection_after_metadata_ = scene_.getScene().captureSelectionStateMetadata();
        }

        const auto selection_after = mapDocumentSelection(
            scene_.getScene(), after_mask ? after_mask : scene_.getScene().getSelectionMask(), true);
        const size_t total_size = std::max({documentSelectionSize(scene_.getScene()),
                                            tensorNumel(selection_before_.mask),
                                            tensorNumel(selection_after)});
        const auto fallback_device =
            (selection_after && selection_after->is_valid())
                ? selection_after->device()
                : ((selection_before_.mask && selection_before_.mask->is_valid())
                       ? selection_before_.mask->device()
                       : lfs::core::Device::CUDA);
        if (selection_change_known_ && !selection_changed_) {
            selection_mask_storage_ = {};
        } else if (selection_change_known_ &&
                   selection_changed_ &&
                   prefer_dense_selection_storage_ &&
                   total_size >= DENSE_SELECTION_SNAPSHOT_THRESHOLD) {
            selection_mask_storage_ = buildDenseTensorSwapStorage(
                selection_before_.mask,
                selection_after.get(),
                total_size,
                fallback_device,
                lfs::core::DataType::UInt8,
                selection_before_.has_selection,
                selection_after_metadata_.has_selection);
        } else {
            selection_mask_storage_ = buildTensorSwapStorage(
                selection_before_.mask,
                selection_after.get(),
                total_size,
                fallback_device,
                lfs::core::DataType::UInt8,
                selection_before_.has_selection,
                selection_after_metadata_.has_selection);
        }
        selection_before_.mask.reset();
    }

    void SceneSnapshot::compactTopology() {
        deleted_mask_storage_.clear();
        combined_deleted_storage_ = {};

        for (const auto& [node_uuid, before] : deleted_masks_before_) {
            const auto* node = scene_.getScene().getNodeByUuid(node_uuid);
            if (!node || !node->model) {
                continue;
            }

            const auto* after_tensor =
                node->model->has_deleted_mask() ? &node->model->deleted() : nullptr;
            const size_t model_size = static_cast<size_t>(node->model->size());
            const size_t total_size =
                std::max({before.total_size, tensorNumel(before.tensor), tensorNumel(after_tensor), model_size});

            auto storage = buildTensorSwapStorage(
                before.tensor,
                after_tensor,
                total_size,
                before.device,
                lfs::core::DataType::Bool,
                before.present,
                node->model->has_deleted_mask());
            if (storage.hasChanges()) {
                deleted_mask_storage_.emplace(node_uuid, std::move(storage));
            }
        }

        deleted_masks_before_.clear();

        payload_diverged_after_.clear();
        for (const auto& [node_uuid, _] : payload_diverged_before_) {
            if (const auto* node = scene_.getScene().getNodeByUuid(node_uuid)) {
                payload_diverged_after_.emplace(node_uuid, node->payload_diverged);
            }
        }

        if (combined_deleted_before_) {
            const auto& before = *combined_deleted_before_;
            const auto* combined = scene_.getScene().isConsolidated()
                                       ? scene_.getScene().getCombinedModel()
                                       : nullptr;
            const auto* after_tensor =
                (combined && combined->has_deleted_mask()) ? &combined->deleted() : nullptr;
            const size_t model_size = combined ? static_cast<size_t>(combined->size()) : 0;
            const size_t total_size =
                std::max({before.total_size,
                          tensorNumel(before.tensor),
                          tensorNumel(after_tensor),
                          model_size});

            combined_deleted_storage_ = buildTensorSwapStorage(
                before.tensor,
                after_tensor,
                total_size,
                before.device,
                lfs::core::DataType::Bool,
                before.present,
                combined && combined->has_deleted_mask());
        }

        combined_deleted_before_.reset();
    }

    void SceneSnapshot::captureAfter() {
        if (hasFlag(captured_, ModifiesFlag::SELECTION)) {
            compactSelection();
        }

        if (hasFlag(captured_, ModifiesFlag::TRANSFORMS)) {
            for (const auto& [node_uuid, _] : transforms_before_) {
                const auto node_id = scene_.getScene().getNodeIdByUuid(node_uuid);
                if (node_id == lfs::core::NULL_NODE) {
                    LOG_WARN("Cannot capture transform after-state: node UUID {} does not resolve",
                             node_uuid.to_string());
                    continue;
                }
                transforms_after_[node_uuid] = scene_.getScene().getNodeTransform(node_id);
            }
        }

        if (hasFlag(captured_, ModifiesFlag::TOPOLOGY)) {
            compactTopology();
        }
        expected_topology_ =
            captureTopologyProof(
                scene_.getScene());
    }

    void SceneSnapshot::captureAfterSelection(
        std::shared_ptr<lfs::core::Tensor> mask,
        lfs::core::Scene::SelectionStateMetadata metadata) {
        selection_after_metadata_ = std::move(metadata);
        compactSelection(mask);
        expected_topology_ = captureTopologyProof(scene_.getScene());
    }

    void SceneSnapshot::completePendingSelectionCounts() {
        scene_.completePendingSelectionCounts();
    }

    bool SceneSnapshot::hasChanges() const {
        if (hasFlag(captured_, ModifiesFlag::SELECTION) &&
            (selection_mask_storage_.hasChanges() ||
             !selectionMetadataEqual(selection_before_, selection_after_metadata_))) {
            return true;
        }

        if (hasFlag(captured_, ModifiesFlag::TRANSFORMS) && transforms_before_ != transforms_after_) {
            return true;
        }

        if (hasFlag(captured_, ModifiesFlag::TOPOLOGY) &&
            (!deleted_mask_storage_.empty() || combined_deleted_storage_.hasChanges() ||
             payload_diverged_before_ != payload_diverged_after_)) {
            return true;
        }

        return false;
    }

    void SceneSnapshot::applySelection(const bool undo_direction) {
        const auto target_metadata = undo_direction
                                         ? lfs::core::Scene::SelectionStateMetadata{
                                               .groups = selection_before_.groups,
                                               .active_group_id = selection_before_.active_group_id,
                                               .next_group_id = selection_before_.next_group_id,
                                               .has_selection = selection_before_.has_selection,
                                           }
                                         : selection_after_metadata_;

        auto current_selection = mapDocumentSelection(scene_.getScene(), scene_.getScene().getSelectionMask(), true);
        const size_t current_total = documentSelectionSize(scene_.getScene());
        if (selection_mask_storage_.hasChanges() &&
            current_total !=
                selection_mask_storage_.total_size) {
            throw HistoryStaleEntryError(
                "Cannot replay selection history after scene topology changed "
                "(recorded and current Gaussian counts differ)");
        }

        const size_t total_size = std::max({selection_mask_storage_.total_size,
                                            current_total,
                                            tensorNumel(current_selection)});
        auto working_mask = materializeMaskTensor(
            current_selection, total_size, selection_mask_storage_.device, lfs::core::DataType::UInt8);

        if (selection_mask_storage_.hasChanges()) {
            applyTensorSwapStorage(working_mask, selection_mask_storage_);
        }

        lfs::core::Scene::SelectionStateSnapshot snapshot;
        snapshot.groups = target_metadata.groups;
        snapshot.active_group_id = target_metadata.active_group_id;
        snapshot.next_group_id = target_metadata.next_group_id;
        snapshot.has_selection = target_metadata.has_selection;
        if (target_metadata.has_selection) {
            snapshot.mask = mapDocumentSelection(
                scene_.getScene(), std::make_shared<lfs::core::Tensor>(std::move(working_mask)), false);
        }
        scene_.getScene().restoreSelectionState(snapshot);
    }

    void SceneSnapshot::applyTopology(const bool undo_direction) {
        bool restored_any = false;

        for (auto& [node_uuid, storage] : deleted_mask_storage_) {
            auto* node = scene_.getScene().getNodeByUuid(node_uuid);
            if (!node || !node->model) {
                continue;
            }

            if (storage.mode == TensorSwapStorageMode::SPARSE &&
                node->model->size() != storage.total_size) {
                throw std::runtime_error("Cannot replay sparse topology history after gaussian count changed");
            }

            const bool target_present = undo_direction ? storage.before_present : storage.after_present;
            const lfs::core::Tensor* current_deleted =
                node->model->has_deleted_mask() ? &node->model->deleted() : nullptr;
            const size_t model_size = static_cast<size_t>(node->model->size());
            const size_t total_size =
                std::max({storage.total_size, model_size, tensorNumel(current_deleted)});
            auto working_mask = materializeMaskTensor(
                current_deleted, total_size, storage.device, lfs::core::DataType::Bool);

            if (storage.hasChanges()) {
                applyTensorSwapStorage(working_mask, storage);
            }

            if (target_present) {
                node->model->deleted() = std::move(working_mask);
            } else {
                node->model->deleted() = lfs::core::Tensor{};
            }
            // Sparse replay can write the existing allocation in place. Every
            // renderer ring slot must observe a new mask version after replay.
            node->model->notify_deleted_mask_changed();
            node->model->refresh_deleted_count();
            restored_any = true;
        }

        if (combined_deleted_storage_.hasChanges()) {
            if (!scene_.getScene().isConsolidated()) {
                throw std::runtime_error("Cannot replay consolidated topology history after scene unconsolidated");
            }

            auto* combined = const_cast<lfs::core::SplatData*>(scene_.getScene().getCombinedModel());
            if (!combined) {
                throw std::runtime_error("Cannot restore consolidated deleted mask without combined model");
            }

            if (combined_deleted_storage_.mode == TensorSwapStorageMode::SPARSE &&
                combined->size() != combined_deleted_storage_.total_size) {
                throw std::runtime_error("Cannot replay consolidated topology history after gaussian count changed");
            }

            const bool target_present =
                undo_direction ? combined_deleted_storage_.before_present : combined_deleted_storage_.after_present;
            const lfs::core::Tensor* current_deleted =
                combined->has_deleted_mask() ? &combined->deleted() : nullptr;
            const size_t model_size = static_cast<size_t>(combined->size());
            const size_t total_size =
                std::max({combined_deleted_storage_.total_size, model_size, tensorNumel(current_deleted)});
            auto working_mask = materializeMaskTensor(
                current_deleted, total_size, combined_deleted_storage_.device, lfs::core::DataType::Bool);

            applyTensorSwapStorage(working_mask, combined_deleted_storage_);

            if (target_present) {
                combined->deleted() = std::move(working_mask);
            } else {
                combined->deleted() = lfs::core::Tensor{};
            }
            combined->notify_deleted_mask_changed();
            combined->refresh_deleted_count();
            restored_any = true;
        }

        const auto& payload_states = undo_direction ? payload_diverged_before_ : payload_diverged_after_;
        for (const auto& [node_uuid, payload_diverged] : payload_states) {
            if (auto* node = scene_.getScene().getNodeByUuid(node_uuid);
                node && node->payload_diverged != payload_diverged) {
                node->payload_diverged = payload_diverged;
                restored_any = true;
            }
        }

        if (restored_any) {
            scene_.getScene().notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
        }
    }

    void SceneSnapshot::undo() {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name_,
            hasFlag(captured_, ModifiesFlag::TOPOLOGY)
                ? &topology_before_
                : nullptr,
            captured_ == ModifiesFlag::TRANSFORMS ? TopologyProofDepth::NodeLevel
                                                  : TopologyProofDepth::Payload);
        if (hasFlag(captured_, ModifiesFlag::SELECTION)) {
            applySelection(true);
        }

        if (hasFlag(captured_, ModifiesFlag::TRANSFORMS)) {
            for (const auto& [node_uuid, transform] : transforms_before_) {
                scene_.getScene().setNodeTransform(scene_.getScene().getNodeIdByUuid(node_uuid), transform);
            }
        }

        if (hasFlag(captured_, ModifiesFlag::TOPOLOGY)) {
            applyTopology(true);
        }
        expected_topology_ =
            captureTopologyProof(
                scene_.getScene());
    }

    void SceneSnapshot::redo() {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name_, nullptr,
            captured_ == ModifiesFlag::TRANSFORMS ? TopologyProofDepth::NodeLevel
                                                  : TopologyProofDepth::Payload);
        if (hasFlag(captured_, ModifiesFlag::SELECTION)) {
            applySelection(false);
        }

        if (hasFlag(captured_, ModifiesFlag::TRANSFORMS)) {
            for (const auto& [node_uuid, transform] : transforms_after_) {
                scene_.getScene().setNodeTransform(scene_.getScene().getNodeIdByUuid(node_uuid), transform);
            }
        }

        if (hasFlag(captured_, ModifiesFlag::TOPOLOGY)) {
            applyTopology(false);
        }
        expected_topology_ =
            captureTopologyProof(
                scene_.getScene());
    }

    size_t SceneSnapshot::estimatedBytes() const {
        size_t total = selection_mask_storage_.estimatedBytes();
        for (const auto& [_, storage] : deleted_mask_storage_) {
            total += storage.estimatedBytes();
        }
        total += combined_deleted_storage_.estimatedBytes();
        for (const auto& [node_uuid, _] : transforms_before_) {
            total += sizeof(glm::mat4) + sizeof(node_uuid);
        }
        for (const auto& [node_uuid, _] : transforms_after_) {
            total += sizeof(glm::mat4) + sizeof(node_uuid);
        }
        for (const auto& [node_uuid, _] : payload_diverged_before_) {
            total += sizeof(bool) + sizeof(node_uuid);
        }
        for (const auto& [node_uuid, _] : payload_diverged_after_) {
            total += sizeof(bool) + sizeof(node_uuid);
        }
        return total;
    }

    DirtyMask SceneSnapshot::dirtyFlags() const {
        return snapshotDirtyFlags(captured_);
    }

    UndoMemoryBreakdown SceneSnapshot::memoryBreakdown() const {
        UndoMemoryBreakdown total = selection_mask_storage_.memoryBreakdown();
        for (const auto& [_, storage] : deleted_mask_storage_) {
            total += storage.memoryBreakdown();
        }
        total += combined_deleted_storage_.memoryBreakdown();
        for (const auto& [node_uuid, _] : transforms_before_) {
            total.cpu_bytes += sizeof(glm::mat4) + sizeof(node_uuid);
        }
        for (const auto& [node_uuid, _] : transforms_after_) {
            total.cpu_bytes += sizeof(glm::mat4) + sizeof(node_uuid);
        }
        return total;
    }

    void SceneSnapshot::offloadToCPU() {
        selection_mask_storage_.offloadToCPU();
        for (auto& [_, storage] : deleted_mask_storage_) {
            storage.offloadToCPU();
        }
        combined_deleted_storage_.offloadToCPU();
    }

    void SceneSnapshot::restoreToPreferredDevice() {
        selection_mask_storage_.restoreToDevice();
        for (auto& [_, storage] : deleted_mask_storage_) {
            storage.restoreToDevice();
        }
        combined_deleted_storage_.restoreToDevice();
    }

    UndoMetadata SceneSnapshot::metadata() const {
        return UndoMetadata{
            .id = "scene.snapshot",
            .label = name_,
            .source = "core",
            .scope = snapshotScope(captured_),
        };
    }

    bool pushSceneSnapshotIfChanged(std::unique_ptr<SceneSnapshot> snapshot) {
        if (!snapshot) {
            return false;
        }
        snapshot->completePendingSelectionCounts();
        if (!snapshot->hasChanges()) {
            return false;
        }
        undoHistory().push(std::move(snapshot));
        return true;
    }

    TensorUndoEntry::TensorUndoEntry(std::string name,
                                     UndoMetadata metadata,
                                     std::string target_name,
                                     lfs::core::Tensor before,
                                     TensorAccessor accessor,
                                     SceneManager* scene)
        : name_(std::move(name)),
          metadata_(std::move(metadata)),
          target_name_(std::move(target_name)),
          accessor_(std::move(accessor)),
          before_(std::move(before)),
          scene_(scene) {
        if (scene_) {
            expected_topology_ =
                captureTopologyProof(
                    scene_->getScene());
        }
        if (!metadata_.label.size()) {
            metadata_.label = name_;
        }
        if (!before_.is_valid()) {
            return;
        }

        tensor_shape_ = before_.shape();
        element_count_ = before_.numel();
        dtype_ = before_.dtype();
        storage_.device = before_.device();
        storage_.dtype = dtype_;
        storage_.total_size = element_count_;
        storage_.before_present = true;
    }

    void TensorUndoEntry::captureAfter() {
        captured_after_ = true;
        if (scene_) {
            expected_topology_ =
                captureTopologyProof(
                    scene_->getScene());
        }
        auto* current = accessor_ ? accessor_() : nullptr;
        if (!before_.is_valid() || !current || !current->is_valid()) {
            LOG_WARN("Tensor undo capture skipped for '{}': missing tensor target '{}'",
                     name_, target_name_);
            return;
        }
        if (current->dtype() != dtype_ || current->numel() != element_count_) {
            LOG_WARN("Tensor undo capture skipped for '{}': incompatible tensor state on '{}'",
                     name_, target_name_);
            return;
        }
        if (element_count_ > static_cast<size_t>(std::numeric_limits<int>::max())) {
            LOG_WARN("Tensor undo capture skipped for '{}': tensor '{}' exceeds supported reshape size",
                     name_, target_name_);
            return;
        }

        const int flat_size = static_cast<int>(element_count_);
        auto before_flat = before_.contiguous().reshape({flat_size});
        auto after_flat = current->contiguous().reshape({flat_size});
        auto before_ptr = std::make_shared<lfs::core::Tensor>(std::move(before_flat));
        storage_ = buildTensorSwapStorage(before_ptr,
                                          &after_flat,
                                          element_count_,
                                          current->device(),
                                          dtype_,
                                          true,
                                          true);
        before_ = lfs::core::Tensor{};
    }

    bool TensorUndoEntry::hasChanges() const {
        return captured_after_ && storage_.hasChanges();
    }

    void TensorUndoEntry::apply() {
        if (scene_ && expected_topology_) {
            requireTopologyProof(
                scene_->getScene(),
                *expected_topology_, name_);
        }
        auto* current = accessor_ ? accessor_() : nullptr;
        if (!current || !current->is_valid()) {
            throw std::runtime_error("Missing tensor target for undo entry '" + target_name_ + "'");
        }
        if (current->dtype() != dtype_ || current->numel() != element_count_) {
            throw std::runtime_error("Incompatible tensor target for undo entry '" + target_name_ + "'");
        }
        if (element_count_ > static_cast<size_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Tensor target for undo entry '" + target_name_ + "' exceeds supported reshape size");
        }

        const int flat_size = static_cast<int>(element_count_);
        if (current->is_view() || !current->is_contiguous()) {
            // A view's storage belongs to someone else: rebind the target to a fresh tensor.
            auto flat = current->contiguous().reshape({flat_size}).clone();
            applyTensorSwapStorage(flat, storage_);
            *current = flat.reshape(tensor_shape_).contiguous();
        } else {
            // Write into the tensor's own storage. Model tensors share it with the renderer, and a
            // replacement tensor would make VkSplat refuse to draw the model.
            auto flat = current->contiguous().reshape({flat_size});
            if (storage_.mode == TensorSwapStorageMode::DENSE) {
                auto swapped = flat.clone();
                applyTensorSwapStorage(swapped, storage_);
                flat.copy_from(swapped);
            } else {
                applyTensorSwapStorage(flat, storage_);
            }
        }
        if (scene_) {
            scene_->getScene().notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
            expected_topology_ =
                captureTopologyProof(
                    scene_->getScene());
        }
    }

    void TensorUndoEntry::undo() {
        apply();
    }

    void TensorUndoEntry::redo() {
        apply();
    }

    DirtyMask TensorUndoEntry::dirtyFlags() const {
        return DirtyFlag::SPLATS;
    }

    ShNCanonicalRowsUndoEntry::ShNCanonicalRowsUndoEntry(std::string name,
                                                         UndoMetadata metadata,
                                                         std::string node_name,
                                                         lfs::core::Tensor indices,
                                                         lfs::core::Tensor before_rows,
                                                         lfs::core::Tensor after_rows,
                                                         SceneManager* scene)
        : name_(std::move(name)),
          metadata_(std::move(metadata)),
          node_name_(std::move(node_name)),
          scene_(scene),
          indices_(std::move(indices)),
          before_rows_(std::move(before_rows)),
          after_rows_(std::move(after_rows)) {
        if (scene_) {
            expected_topology_ =
                captureTopologyProof(
                    scene_->getScene());
        }
        if (!metadata_.label.size()) {
            metadata_.label = name_;
        }
        if (before_rows_.is_valid()) {
            preferred_device_ = before_rows_.device();
        } else if (after_rows_.is_valid()) {
            preferred_device_ = after_rows_.device();
        } else if (indices_.is_valid()) {
            preferred_device_ = indices_.device();
        }
        if (indices_.is_valid() && indices_.numel() > 0) {
            const auto indices_cpu = indices_.cpu().contiguous();
            const auto* const indices_data = indices_cpu.ptr<int>();
            if (!indices_data || indices_data[0] < 0) {
                throw std::runtime_error("Cannot capture shN history with invalid indices");
            }
            max_index_ = static_cast<size_t>(
                *std::max_element(indices_data, indices_data + indices_cpu.numel()));
        }
    }

    size_t ShNCanonicalRowsUndoEntry::estimatedBytes() const {
        return tensorBytes(indices_) + tensorBytes(before_rows_) + tensorBytes(after_rows_);
    }

    UndoMemoryBreakdown ShNCanonicalRowsUndoEntry::memoryBreakdown() const {
        UndoMemoryBreakdown total;
        total += tensorMemory(indices_);
        total += tensorMemory(before_rows_);
        total += tensorMemory(after_rows_);
        return total;
    }

    void ShNCanonicalRowsUndoEntry::offloadToCPU() {
        offloadTensor(indices_);
        offloadTensor(before_rows_);
        offloadTensor(after_rows_);
    }

    void ShNCanonicalRowsUndoEntry::restoreToPreferredDevice() {
        restoreTensorToDevice(indices_, preferred_device_);
        restoreTensorToDevice(before_rows_, preferred_device_);
        restoreTensorToDevice(after_rows_, preferred_device_);
    }

    void ShNCanonicalRowsUndoEntry::apply(const lfs::core::Tensor& rows) {
        if (!scene_) {
            throw std::runtime_error("Missing tensor target for undo entry '" + node_name_ + ".shN'");
        }
        if (expected_topology_) {
            requireTopologyProof(
                scene_->getScene(),
                *expected_topology_, name_);
        }
        auto* node = scene_->getScene().getMutableNode(node_name_);
        if (!node || !node->model) {
            throw std::runtime_error("Missing tensor target for undo entry '" + node_name_ + ".shN'");
        }
        auto& model = *node->model;
        if (!model.shN_raw().is_valid() || model.shN_raw().numel() == 0) {
            throw std::runtime_error("Incompatible tensor target for undo entry '" + node_name_ + ".shN'");
        }
        if (!rows.is_valid() || rows.ndim() < 2) {
            throw std::runtime_error("Incompatible tensor target for undo entry '" + node_name_ + ".shN'");
        }
        const size_t K = rows.size(1);
        if (model.max_sh_coeffs_rest() != K) {
            throw std::runtime_error("Incompatible tensor target for undo entry '" + node_name_ + ".shN'");
        }
        if (!indices_.is_valid()) {
            throw std::runtime_error("Incompatible tensor target for undo entry '" + node_name_ + ".shN'");
        }
        const size_t model_size = model.size();
        if (!max_index_ || *max_index_ >= model_size) {
            throw std::runtime_error("Incompatible tensor target for undo entry '" + node_name_ + ".shN'");
        }

        lfs::core::Tensor canon = model.shN_canonical();
        lfs::core::Tensor idx = indices_;
        if (idx.device() != canon.device()) {
            idx = idx.to(canon.device());
        }
        if (idx.dtype() != lfs::core::DataType::Int32) {
            idx = idx.to(lfs::core::DataType::Int32);
        }
        lfs::core::Tensor src = rows;
        if (src.device() != canon.device()) {
            src = src.to(canon.device());
        }
        canon.index_copy_(0, idx, src);
        model.shN_set_from_canonical(canon, model.means().capacity());
        scene_->getScene().notifyMutation(lfs::core::Scene::MutationType::MODEL_CHANGED);
        expected_topology_ =
            captureTopologyProof(
                scene_->getScene());
    }

    void ShNCanonicalRowsUndoEntry::undo() {
        apply(before_rows_);
    }

    void ShNCanonicalRowsUndoEntry::redo() {
        apply(after_rows_);
    }

    DirtyMask ShNCanonicalRowsUndoEntry::dirtyFlags() const {
        return DirtyFlag::SPLATS;
    }

    namespace {
        SceneTopologyProof captureCropVolumeTopology(SceneManager& manager, const lfs::core::Uuid& volume_uuid) {
            const auto& scene = manager.getScene();
            const auto* volume = scene.getNodeByUuid(volume_uuid);
            const auto* frame = volume ? scene.getNodeById(volume->parent_id) : nullptr;
            const auto* sequence = frame ? scene.getNodeById(frame->parent_id) : nullptr;
            if (!sequence || sequence->type != lfs::core::NodeType::PLY_SEQUENCE)
                return captureTopologyProof(scene);

            const auto scope = SceneGraphPatchEntry::captureStateByIds(
                manager, {volume->id}, {.include_selected_nodes = false, .include_scene_context = false, .scoped_topology = true});
            return captureTopologyProof(scene, &scope);
        }
    } // namespace

    CropBoxUndoEntry::CropBoxUndoEntry(SceneManager& scene,
                                       RenderingManager* rendering_manager,
                                       std::string node_name,
                                       lfs::core::CropBoxData before,
                                       glm::mat4 transform_before,
                                       bool show_before,
                                       bool use_before)
        : scene_(scene),
          rendering_manager_(rendering_manager),
          node_name_(std::move(node_name)),
          before_(std::move(before)),
          transform_before_(transform_before),
          show_before_(show_before),
          use_before_(use_before) {
        if (const auto* node =
                scene_.getScene().getNode(
                    node_name_)) {
            node_uuid_ = node->uuid;
        }
        expected_topology_ =
            captureCropVolumeTopology(scene_, node_uuid_);
        captureAfter();
    }

    void CropBoxUndoEntry::captureAfter() {
        const auto* node = scene_.getScene().getNode(node_name_);
        if (!node || !node->cropbox) {
            LOG_WARN("CropBox node '{}' removed during undo capture", node_name_);
            after_ = before_;
            transform_after_ = transform_before_;
            show_after_ = show_before_;
            use_after_ = use_before_;
            return;
        }
        after_ = *node->cropbox;
        transform_after_ = scene_.getNodeTransform(node_name_);
        show_after_ = node->visible;
        use_after_ = node->cropbox->enabled;
    }

    void CropBoxUndoEntry::undo() {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name());
        auto* node =
            scene_.getScene().getNodeByUuid(
                node_uuid_);
        if (!node || !node->cropbox) {
            throw HistoryCorruptionError(
                "Cannot replay crop-box history after its node changed");
        }
        *node->cropbox = before_;
        scene_.getScene().notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
        scene_.setNodeTransform(
            node->name, transform_before_);
        scene_.setNodeVisibility(
            node->id, show_before_);
        if (rendering_manager_) {
            auto settings = rendering_manager_->getSettings();
            settings.show_crop_box = show_before_;
            settings.use_crop_box = before_.enabled;
            rendering_manager_->updateSettings(settings);
        }
        expected_topology_ =
            captureCropVolumeTopology(scene_, node_uuid_);
    }

    void CropBoxUndoEntry::redo() {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name());
        auto* node =
            scene_.getScene().getNodeByUuid(
                node_uuid_);
        if (!node || !node->cropbox) {
            throw HistoryCorruptionError(
                "Cannot replay crop-box history after its node changed");
        }
        *node->cropbox = after_;
        scene_.getScene().notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
        scene_.setNodeTransform(
            node->name, transform_after_);
        scene_.setNodeVisibility(
            node->id, show_after_);
        if (rendering_manager_) {
            auto settings = rendering_manager_->getSettings();
            settings.show_crop_box = show_after_;
            settings.use_crop_box = after_.enabled;
            rendering_manager_->updateSettings(settings);
        }
        expected_topology_ =
            captureCropVolumeTopology(scene_, node_uuid_);
    }

    bool CropBoxUndoEntry::hasChanges() const {
        return !cropBoxesEqual(before_, after_) ||
               transform_before_ != transform_after_ ||
               show_before_ != show_after_ ||
               use_before_ != use_after_;
    }

    UndoMetadata CropBoxUndoEntry::metadata() const {
        return UndoMetadata{
            .id = "cropbox.transform",
            .label = "Crop Box Transform",
            .source = "ui",
            .scope = "cropbox",
        };
    }

    DirtyMask CropBoxUndoEntry::dirtyFlags() const {
        return DirtyFlag::SPLATS | DirtyFlag::OVERLAY;
    }

    EllipsoidUndoEntry::EllipsoidUndoEntry(SceneManager& scene,
                                           RenderingManager* rendering_manager,
                                           std::string node_name,
                                           lfs::core::EllipsoidData before,
                                           glm::mat4 transform_before,
                                           bool show_before,
                                           bool use_before)
        : scene_(scene),
          rendering_manager_(rendering_manager),
          node_name_(std::move(node_name)),
          before_(std::move(before)),
          transform_before_(transform_before),
          show_before_(show_before),
          use_before_(use_before) {
        if (const auto* node =
                scene_.getScene().getNode(
                    node_name_)) {
            node_uuid_ = node->uuid;
        }
        expected_topology_ =
            captureCropVolumeTopology(scene_, node_uuid_);
        captureAfter();
    }

    void EllipsoidUndoEntry::captureAfter() {
        const auto* node = scene_.getScene().getNode(node_name_);
        if (!node || !node->ellipsoid) {
            LOG_WARN("Ellipsoid node '{}' removed during undo capture", node_name_);
            after_ = before_;
            transform_after_ = transform_before_;
            show_after_ = show_before_;
            use_after_ = use_before_;
            return;
        }
        after_ = *node->ellipsoid;
        transform_after_ = scene_.getNodeTransform(node_name_);
        show_after_ = node->visible;
        use_after_ = node->ellipsoid->enabled;
    }

    void EllipsoidUndoEntry::undo() {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name());
        auto* node =
            scene_.getScene().getNodeByUuid(
                node_uuid_);
        if (!node || !node->ellipsoid) {
            throw HistoryCorruptionError(
                "Cannot replay ellipsoid history after its node changed");
        }
        *node->ellipsoid = before_;
        scene_.getScene().notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
        scene_.setNodeTransform(
            node->name, transform_before_);
        scene_.setNodeVisibility(
            node->id, show_before_);
        if (rendering_manager_) {
            auto settings = rendering_manager_->getSettings();
            settings.show_ellipsoid = show_before_;
            settings.use_ellipsoid = before_.enabled;
            rendering_manager_->updateSettings(settings);
        }
        expected_topology_ =
            captureCropVolumeTopology(scene_, node_uuid_);
    }

    void EllipsoidUndoEntry::redo() {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name());
        auto* node =
            scene_.getScene().getNodeByUuid(
                node_uuid_);
        if (!node || !node->ellipsoid) {
            throw HistoryCorruptionError(
                "Cannot replay ellipsoid history after its node changed");
        }
        *node->ellipsoid = after_;
        scene_.getScene().notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
        scene_.setNodeTransform(
            node->name, transform_after_);
        scene_.setNodeVisibility(
            node->id, show_after_);
        if (rendering_manager_) {
            auto settings = rendering_manager_->getSettings();
            settings.show_ellipsoid = show_after_;
            settings.use_ellipsoid = after_.enabled;
            rendering_manager_->updateSettings(settings);
        }
        expected_topology_ =
            captureCropVolumeTopology(scene_, node_uuid_);
    }

    bool EllipsoidUndoEntry::hasChanges() const {
        return !ellipsoidsEqual(before_, after_) ||
               transform_before_ != transform_after_ ||
               show_before_ != show_after_ ||
               use_before_ != use_after_;
    }

    UndoMetadata EllipsoidUndoEntry::metadata() const {
        return UndoMetadata{
            .id = "ellipsoid.transform",
            .label = "Ellipsoid Transform",
            .source = "ui",
            .scope = "ellipsoid",
        };
    }

    DirtyMask EllipsoidUndoEntry::dirtyFlags() const {
        return DirtyFlag::SPLATS | DirtyFlag::OVERLAY;
    }

    CropPolygonUndoEntry::CropPolygonUndoEntry(SceneManager& scene,
                                               std::string node_name,
                                               lfs::core::CropPolygonData before,
                                               glm::mat4 transform_before,
                                               const bool show_before)
        : scene_(scene),
          node_name_(std::move(node_name)),
          before_(std::move(before)),
          transform_before_(transform_before),
          show_before_(show_before) {
        if (const auto* node = scene_.getScene().getNode(node_name_)) {
            node_uuid_ = node->uuid;
        }
        expected_topology_ = captureCropVolumeTopology(scene_, node_uuid_);
        captureAfter();
    }

    void CropPolygonUndoEntry::captureAfter() {
        const auto* node = scene_.getScene().getNode(node_name_);
        if (!node || !node->crop_polygon) {
            LOG_WARN("Crop polygon node '{}' removed during undo capture", node_name_);
            after_ = before_;
            transform_after_ = transform_before_;
            show_after_ = show_before_;
            return;
        }
        after_ = *node->crop_polygon;
        transform_after_ = scene_.getNodeTransform(node_name_);
        show_after_ = node->visible;
    }

    void CropPolygonUndoEntry::apply(const lfs::core::CropPolygonData& data, const glm::mat4& transform,
                                     const bool show) {
        requireTopologyProof(scene_.getScene(), expected_topology_, name());
        auto* node = scene_.getScene().getNodeByUuid(node_uuid_);
        if (!node || !node->crop_polygon) {
            throw HistoryCorruptionError("Cannot replay crop polygon history after its node changed");
        }
        *node->crop_polygon = data;
        scene_.getScene().notifyMutation(lfs::core::Scene::MutationType::TRANSFORM_CHANGED);
        scene_.setNodeTransform(node->name, transform);
        scene_.setNodeVisibility(node->id, show);
        expected_topology_ = captureCropVolumeTopology(scene_, node_uuid_);
    }

    void CropPolygonUndoEntry::undo() {
        apply(before_, transform_before_, show_before_);
    }

    void CropPolygonUndoEntry::redo() {
        apply(after_, transform_after_, show_after_);
    }

    bool CropPolygonUndoEntry::hasChanges() const {
        return !cropPolygonsEqual(before_, after_) ||
               transform_before_ != transform_after_ ||
               show_before_ != show_after_;
    }

    UndoMetadata CropPolygonUndoEntry::metadata() const {
        return UndoMetadata{
            .id = "crop_polygon.transform",
            .label = "Crop Polygon Transform",
            .source = "ui",
            .scope = "crop_polygon",
        };
    }

    size_t CropPolygonUndoEntry::estimatedBytes() const {
        return sizeof(*this) + node_name_.size() +
               (before_.vertices.size() + after_.vertices.size()) * sizeof(glm::vec2);
    }

    DirtyMask CropPolygonUndoEntry::dirtyFlags() const {
        return DirtyFlag::SPLATS | DirtyFlag::OVERLAY;
    }

    PropertyChangeUndoEntry::PropertyChangeUndoEntry(std::string property_path,
                                                     std::any before,
                                                     std::any after,
                                                     std::function<void(const std::any&)> applier,
                                                     SceneManager* scene)
        : property_path_(std::move(property_path)),
          label_(propertyUndoLabel(property_path_)),
          before_(std::move(before)),
          after_(std::move(after)),
          applier_(std::move(applier)),
          estimated_bytes_(estimateAnyBytes(before_) + estimateAnyBytes(after_)),
          updated_at_(std::chrono::steady_clock::now()),
          scene_(scene) {
        if (scene_) {
            expected_topology_ =
                captureTopologyProof(
                    scene_->getScene());
        }
    }

    void PropertyChangeUndoEntry::undo() {
        if (scene_ && expected_topology_) {
            requireTopologyProof(
                scene_->getScene(),
                *expected_topology_, name());
        }
        applier_(before_);
        if (scene_) {
            expected_topology_ =
                captureTopologyProof(
                    scene_->getScene());
        }
    }

    void PropertyChangeUndoEntry::redo() {
        if (scene_ && expected_topology_) {
            requireTopologyProof(
                scene_->getScene(),
                *expected_topology_, name());
        }
        applier_(after_);
        if (scene_) {
            expected_topology_ =
                captureTopologyProof(
                    scene_->getScene());
        }
    }

    UndoMetadata PropertyChangeUndoEntry::metadata() const {
        return UndoMetadata{
            .id = property_path_,
            .label = label_,
            .source = "property",
            .scope = propertyUndoScope(property_path_),
        };
    }

    bool PropertyChangeUndoEntry::tryMerge(const UndoEntry& incoming) {
        const auto* next = dynamic_cast<const PropertyChangeUndoEntry*>(&incoming);
        if (!next || next->property_path_ != property_path_ || next->updated_at_ < updated_at_) {
            return false;
        }
        if (expected_topology_ !=
            next->expected_topology_) {
            return false;
        }

        if ((next->updated_at_ - updated_at_) > PROPERTY_COALESCE_WINDOW) {
            return false;
        }

        after_ = next->after_;
        updated_at_ = next->updated_at_;
        estimated_bytes_ = estimateAnyBytes(before_) + estimateAnyBytes(after_);
        expected_topology_ =
            next->expected_topology_;
        return true;
    }

    DirtyMask PropertyChangeUndoEntry::dirtyFlags() const {
        return propertyDirtyFlags(property_path_);
    }

    std::vector<SceneGraphNodeMetadataSnapshot> SceneGraphMetadataEntry::captureNodes(
        const SceneManager& scene_manager,
        const std::vector<std::string>& node_names) {
        std::vector<SceneGraphNodeMetadataSnapshot> snapshots;
        std::set<std::string> seen;
        snapshots.reserve(node_names.size());
        for (const auto& node_name : node_names) {
            if (node_name.empty() || !seen.insert(node_name).second) {
                continue;
            }
            const auto* node = scene_manager.getScene().getNode(node_name);
            if (!node) {
                continue;
            }
            snapshots.push_back(captureNodeMetadataSnapshot(scene_manager, *node));
        }
        return snapshots;
    }

    SceneGraphMetadataEntry::SceneGraphMetadataEntry(SceneManager& scene,
                                                     std::string name,
                                                     std::vector<SceneGraphNodeMetadataDiff> diffs)
        : scene_(scene),
          name_(std::move(name)),
          diffs_(std::move(diffs)),
          updated_at_(std::chrono::steady_clock::now()),
          expected_topology_(
              captureTopologyProof(
                  scene.getScene())) {}

    void SceneGraphMetadataEntry::apply(const bool use_after_state) {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name_, nullptr, TopologyProofDepth::NodeLevel);
        lfs::core::Scene::Transaction txn(scene_.getScene());

        struct AppliedMetadataSnapshot {
            SceneGraphNodeMetadataSnapshot original;
        };

        std::vector<AppliedMetadataSnapshot> applied;
        applied.reserve(diffs_.size());

        for (const auto& diff : diffs_) {
            const auto& target = use_after_state ? diff.after : diff.before;
            const auto current_name = resolveExistingNodeName(scene_.getScene(), target.uuid);
            if (current_name.empty()) {
                throw std::runtime_error("Cannot restore scene node metadata for '" + target.name + "'");
            }

            const auto* current_node = scene_.getScene().getNode(current_name);
            if (!current_node) {
                throw std::runtime_error("Cannot restore scene node metadata for '" + target.name + "'");
            }

            AppliedMetadataSnapshot rollback_state{
                .original = captureNodeMetadataSnapshot(scene_, *current_node),
            };

            try {
                applyNodeMetadataSnapshot(scene_, target, true);
            } catch (const HistoryCorruptionError&) {
                throw;
            } catch (...) {
                try {
                    for (auto it = applied.rbegin(); it != applied.rend(); ++it) {
                        applyNodeMetadataSnapshot(scene_, it->original, false);
                    }
                } catch (const std::exception& rollback_error) {
                    throw HistoryCorruptionError(
                        "Failed to rollback scene graph metadata entry '" + name_ + "': " +
                        std::string(rollback_error.what()));
                } catch (...) {
                    throw HistoryCorruptionError(
                        "Failed to rollback scene graph metadata entry '" + name_ + "': unknown exception");
                }
                throw;
            }

            applied.push_back(std::move(rollback_state));
        }
        expected_topology_ =
            captureTopologyProof(
                scene_.getScene());
    }

    void SceneGraphMetadataEntry::undo() {
        apply(false);
    }

    void SceneGraphMetadataEntry::redo() {
        apply(true);
    }

    size_t SceneGraphMetadataEntry::estimatedBytes() const {
        size_t total = 0;
        for (const auto& diff : diffs_) {
            total += estimateMetadataBytes(diff.before);
            total += estimateMetadataBytes(diff.after);
        }
        return total;
    }

    bool SceneGraphMetadataEntry::tryMerge(const UndoEntry& incoming) {
        const auto* next = dynamic_cast<const SceneGraphMetadataEntry*>(&incoming);
        if (!next || next->name_ != name_ || next->updated_at_ < updated_at_) {
            return false;
        }

        if ((next->updated_at_ - updated_at_) > PROPERTY_COALESCE_WINDOW) {
            return false;
        }

        if (diffs_.size() != next->diffs_.size()) {
            return false;
        }

        const auto merge_key = [](const SceneGraphNodeMetadataDiff& diff) {
            std::array<std::string, 2> names{diff.before.name, diff.after.name};
            std::sort(names.begin(), names.end());
            return names;
        };

        for (size_t i = 0; i < diffs_.size(); ++i) {
            if (diffs_[i].before.uuid != next->diffs_[i].before.uuid ||
                diffs_[i].after.uuid != next->diffs_[i].after.uuid ||
                merge_key(diffs_[i]) != merge_key(next->diffs_[i])) {
                return false;
            }
        }

        for (size_t i = 0; i < diffs_.size(); ++i) {
            diffs_[i].after = next->diffs_[i].after;
        }
        updated_at_ = next->updated_at_;
        expected_topology_ =
            next->expected_topology_;
        return true;
    }

    UndoMetadata SceneGraphMetadataEntry::metadata() const {
        return UndoMetadata{
            .id = "scene_graph.metadata",
            .label = name_,
            .source = "core",
            .scope = "scene_graph",
        };
    }

    DirtyMask SceneGraphMetadataEntry::dirtyFlags() const {
        return sceneGraphMetadataDirtyFlags();
    }

    CameraTrainingMaskEntry::CameraTrainingMaskEntry(
        SceneManager& scene, std::string name, std::vector<CameraTrainingFlagDiff> diffs,
        std::optional<CameraTrainingScheduleDiff> schedule_diff)
        : scene_(scene),
          name_(std::move(name)),
          diffs_(std::move(diffs)),
          schedule_diff_(std::move(schedule_diff)) {}

    void CameraTrainingMaskEntry::apply(const bool use_after_state) {
        std::vector<lfs::core::Scene::CameraTrainingFlag> flags;
        flags.reserve(diffs_.size());
        for (const auto& diff : diffs_) {
            const auto id = scene_.getScene().getNodeIdByUuid(diff.camera_uuid);
            const auto* const node = scene_.getScene().getNodeById(id);
            if (!node || node->type != lfs::core::NodeType::CAMERA || node->isExternalPreview()) {
                throw HistoryStaleEntryError(LOC("scene.camera_training_history_stale"));
            }
            flags.push_back({
                .camera_id = id,
                .enabled = use_after_state ? diff.after : diff.before,
            });
        }

        const ParameterManager::StepScheduleState* expected_schedule = nullptr;
        const ParameterManager::StepScheduleState* target_schedule = nullptr;
        const ParameterManager::StepScheduleEligibility* target_eligibility = nullptr;
        if (schedule_diff_) {
            expected_schedule = use_after_state ? &schedule_diff_->before : &schedule_diff_->after;
            target_schedule = use_after_state ? &schedule_diff_->after : &schedule_diff_->before;
            target_eligibility = use_after_state ? &schedule_diff_->after_eligibility
                                                 : &schedule_diff_->before_eligibility;
        }
        auto result = scene_.restoreCameraTrainingFlagsFromHistory(
            flags, expected_schedule, target_schedule, target_eligibility);
        if (!result) {
            if (result.error().code() == lfs::ErrorCode::NotFound) {
                throw HistoryStaleEntryError(std::string(result.error().user_message()));
            }
            throw std::runtime_error(std::string(result.error().user_message()));
        }
    }

    void CameraTrainingMaskEntry::undo() {
        apply(false);
    }

    void CameraTrainingMaskEntry::redo() {
        apply(true);
    }

    UndoMetadata CameraTrainingMaskEntry::metadata() const {
        return UndoMetadata{
            .id = "scene_graph.camera_training_mask",
            .label = name_,
            .source = "core",
            .scope = "scene_graph",
        };
    }

    size_t CameraTrainingMaskEntry::estimatedBytes() const {
        size_t bytes = sizeof(*this) + name_.capacity() +
                       diffs_.capacity() * sizeof(CameraTrainingFlagDiff);
        if (schedule_diff_) {
            bytes += schedule_diff_->before.estimatedDynamicBytes() +
                     schedule_diff_->after.estimatedDynamicBytes();
        }
        return bytes;
    }

    DirtyMask CameraTrainingMaskEntry::dirtyFlags() const {
        return DirtyFlag::CAMERA | DirtyFlag::VIEWPORT;
    }

    SceneGraphStateSnapshot SceneGraphPatchEntry::captureState(const SceneManager& scene_manager,
                                                               const std::vector<std::string>& root_names,
                                                               const SceneGraphCaptureOptions options) {
        std::vector<lfs::core::NodeId> root_ids;
        root_ids.reserve(root_names.size());
        for (const auto& name : root_names) {
            const auto id = scene_manager.getScene().getNodeIdByName(name);
            if (id != lfs::core::NULL_NODE) {
                root_ids.push_back(id);
            }
        }
        return captureStateByIds(scene_manager, root_ids, options);
    }

    SceneGraphStateSnapshot SceneGraphPatchEntry::captureStateByIds(const SceneManager& scene_manager,
                                                                    const std::vector<lfs::core::NodeId>& root_ids,
                                                                    const SceneGraphCaptureOptions options) {
        SceneGraphStateSnapshot snapshot;
        snapshot.preserve_node_ids = options.preserve_node_ids;
        snapshot.scoped_topology = options.scoped_topology;
        snapshot.preserve_stream_frame_visibility = options.preserve_stream_frame_visibility;
        if (options.include_selected_nodes) {
            const auto selected_node_ids = scene_manager.getSelectedNodeIds();
            std::vector<std::string> selected_node_names;
            std::vector<lfs::core::Uuid> selected_node_uuids;
            selected_node_names.reserve(selected_node_ids.size());
            selected_node_uuids.reserve(selected_node_ids.size());
            for (const auto id : selected_node_ids) {
                if (const auto* node = scene_manager.getScene().getNodeById(id);
                    node && !node->uuid.is_nil()) {
                    selected_node_names.push_back(node->name);
                    selected_node_uuids.push_back(node->uuid);
                }
            }
            snapshot.selected_node_names = std::move(selected_node_names);
            snapshot.selected_node_uuids = std::move(selected_node_uuids);
        }
        if (options.include_scene_context) {
            const auto training_model_uuid = documentTrainingModelUuid(scene_manager.getScene());
            const std::string training_model_node_name =
                training_model_uuid.is_nil() ? std::string{} : scene_manager.getScene().getTrainingModelNodeName();
            const auto colmap_source = scene_manager.getColmapExportSource();
            snapshot.context = SceneGraphContextSnapshot{
                .content_type = static_cast<int>(scene_manager.getContentType()),
                .dataset_path = scene_manager.getDatasetPath(),
                .colmap_from_scene = colmap_source && colmap_source->from_scene,
                .training_model_uuid = training_model_uuid,
                .training_model_node_name = training_model_node_name,
                .camera_masks = scene_manager.getDatasetCameraMasks(),
            };
        }

        std::vector<lfs::core::NodeId> unique_ids;
        unique_ids.reserve(root_ids.size());
        std::set<lfs::core::NodeId> seen;
        for (const auto id : root_ids) {
            if (id != lfs::core::NULL_NODE && seen.insert(id).second) {
                unique_ids.push_back(id);
            }
        }

        const auto& scene = scene_manager.getScene();
        const auto scene_roots = scene.getRootNodes();
        const std::set<lfs::core::NodeId> scene_root_ids(scene_roots.begin(), scene_roots.end());
        snapshot.complete_root_order = unique_ids.size() == scene_roots.size() &&
                                       std::ranges::all_of(unique_ids, [&](const auto id) {
                                           return scene_root_ids.contains(id);
                                       });
        const std::set<lfs::core::NodeId> requested(unique_ids.begin(), unique_ids.end());
        std::vector<const lfs::core::SceneNode*> root_nodes;
        root_nodes.reserve(unique_ids.size());
        for (const auto id : unique_ids) {
            const auto* node = scene.getNodeById(id);
            // Sequencer projection nodes are rebuilt by camera-key history.
            // Scoped scene edits must neither restore nor require their old UUIDs.
            if (!node || (options.scoped_topology && isSequencerProjectionNode(node->type)) ||
                (snapshot.complete_root_order && isTransientOnly(scene, *node))) {
                continue;
            }

            bool covered_by_parent = false;
            for (auto parent_id = node->parent_id; parent_id != lfs::core::NULL_NODE;) {
                const auto* parent = scene.getNodeById(parent_id);
                if (!parent) {
                    break;
                }
                if (requested.contains(parent_id)) {
                    covered_by_parent = true;
                    break;
                }
                parent_id = parent->parent_id;
            }

            if (!covered_by_parent) {
                root_nodes.push_back(node);
            }
        }

        const std::function<bool(const lfs::core::SceneNode&)> tree_contains_splat =
            [&](const lfs::core::SceneNode& node) {
                if (node.type == lfs::core::NodeType::SPLAT) {
                    return true;
                }
                return std::ranges::any_of(node.children, [&](const lfs::core::NodeId child_id) {
                    const auto* child = scene.getNodeById(child_id);
                    return child && tree_contains_splat(*child);
                });
            };

        lfs::core::Scene::PerNodeSelectionSlices selection_slices;
        if (std::ranges::any_of(root_nodes, [&](const auto* root) {
                return root && tree_contains_splat(*root);
            })) {
            selection_slices = scene.capturePerNodeSelectionSlices();
        }

        std::unordered_set<lfs::core::Uuid> payload_uuids;
        if (options.payload_uuids) {
            payload_uuids.insert(options.payload_uuids->begin(), options.payload_uuids->end());
        }
        const bool capture_all_payloads = !options.payload_uuids.has_value();

        std::unordered_map<lfs::core::NodeId, std::unordered_map<lfs::core::NodeId, int>> sibling_positions;
        const auto sibling_position = [&](const lfs::core::SceneNode& node) {
            const auto [positions, inserted] = sibling_positions.try_emplace(node.parent_id);
            if (inserted) {
                const auto* parent = scene.getNodeById(node.parent_id);
                const auto& siblings = parent ? parent->children : scene_roots;
                for (size_t i = 0; i < siblings.size(); ++i)
                    positions->second.emplace(siblings[i], static_cast<int>(i));
            }
            const auto it = positions->second.find(node.id);
            return it == positions->second.end() ? -1 : it->second;
        };

        snapshot.roots.reserve(root_nodes.size());
        for (const auto* root : root_nodes) {
            assert(root);
            snapshot.roots.push_back(
                captureNodeSnapshot(scene_manager, *root, sibling_position(*root), options.mode, selection_slices,
                                    payload_uuids, capture_all_payloads, options.scoped_topology,
                                    options.capture_splat_payload_on_cpu));
        }

        return snapshot;
    }

    SceneGraphPatchEntry::SceneGraphPatchEntry(SceneManager& scene,
                                               std::string name,
                                               SceneGraphStateSnapshot before,
                                               SceneGraphStateSnapshot after)
        : scene_(scene),
          name_(std::move(name)),
          before_(std::move(before)),
          after_(std::move(after)),
          expected_topology_(
              captureTopologyProof(
                  scene.getScene(), &after_)) {
        retainRemovedPlySources();
    }

    void SceneGraphPatchEntry::retainRemovedPlySources() {
        removed_ply_sources_.clear();
        auto* const gui = services().sceneOrNull() == &scene_ ? services().guiOrNull() : nullptr;
        if (before_.roots.empty() || !gui || !gui->sequencerUI().hasAppendedPlySources())
            return;

        // A removed source stays registered only while this patch can restore its node.
        auto& sequencer = gui->sequencerUI();
        for (const auto& uuid : uuidsToRemove(after_, before_)) {
            if (auto owner = sequencer.retainAppendedPlySource(uuid))
                removed_ply_sources_.push_back(std::move(owner));
        }
    }

    void SceneGraphPatchEntry::applyState(const SceneGraphStateSnapshot& desired,
                                          const SceneGraphStateSnapshot& current) {
        requireTopologyProof(
            scene_.getScene(),
            expected_topology_, name_, nullptr, TopologyProofDepth::Payload,
            &pending_hydration_nodes_);
        auto& scene = scene_.getScene();
        auto uuids_to_remove = uuidsToRemove(desired, current);
        if (current.complete_root_order) {
            std::unordered_set<lfs::core::Uuid> desired_uuids;
            for (const auto& root : desired.roots) {
                collectSnapshotUuids(root, desired_uuids);
            }
            for (const auto* node : scene_.getScene().getNodes()) {
                if (node && !desired_uuids.contains(node->uuid) && !isTransientSubtree(scene_.getScene(), *node) &&
                    (!current.scoped_topology || !isSequencerProjectionNode(node->type))) {
                    uuids_to_remove.insert(node->uuid);
                }
            }
        }

        // Scene::Transaction batches events only. All logical failure paths must be
        // exhausted before the first removal so an invalid snapshot cannot partially
        // replace the live tree.
        auto restore_plan = prepareRestorePlan(scene_, desired, uuids_to_remove);
        std::unordered_map<lfs::core::Uuid, PendingHydratedPayload> restored_deferred;
        std::vector<lfs::core::Uuid> restored_deferred_uuids;
        for (const auto& prepared : restore_plan.nodes) {
            if (prepared.snapshot->payload_hydration ==
                lfs::core::PayloadHydrationState::Unloaded) {
                restored_deferred.emplace(
                    prepared.snapshot->uuid,
                    PendingHydratedPayload{
                        .payload_diverged = prepared.snapshot->payload_diverged,
                    });
                restored_deferred_uuids.push_back(prepared.snapshot->uuid);
            }
        }
        const auto removal_roots = removalRoots(scene, uuids_to_remove);
        std::unordered_set<lfs::core::Uuid> desired_uuids;
        for (const auto& root : desired.roots)
            collectSnapshotUuids(root, desired_uuids);
        const bool translates_selection =
            snapshotStateContainsSplat(desired) || snapshotStateContainsSplat(current);
        lfs::core::Scene::PerNodeSelectionSlices selection_slices;
        if (translates_selection) {
            selection_slices = scene.capturePerNodeSelectionSlices();
            std::erase_if(selection_slices, [&](const auto& item) {
                return uuids_to_remove.contains(item.first);
            });
            for (auto& [uuid, slice] : restore_plan.selection_slices) {
                selection_slices.insert_or_assign(uuid, std::move(slice));
            }
        }

        // The viewport draws from pointers to meshes that this may remove or replace.
        if (std::ranges::any_of(current.roots, snapshotContainsMesh) ||
            std::ranges::any_of(desired.roots, snapshotContainsMesh)) {
            if (auto* const rendering = services().renderingOrNull())
                rendering->clearVulkanMeshFrame();
        }

        {
            lfs::core::Scene::Transaction txn(scene);

            if (restore_plan.combined_model_allocator) {
                scene.setCombinedModelAllocator(std::move(restore_plan.combined_model_allocator));
            }

            const auto subtree_contains_desired = [&](const auto& self, const lfs::core::NodeId id) -> bool {
                const auto* node = scene.getNodeById(id);
                if (!node)
                    return false;
                if (desired_uuids.contains(node->uuid))
                    return true;
                return std::ranges::any_of(node->children, [&](const lfs::core::NodeId child_id) {
                    return self(self, child_id);
                });
            };
            const auto remove_exclusive_children = [&](const auto& self, const lfs::core::NodeId id) -> void {
                const auto* node = scene.getNodeById(id);
                if (!node)
                    return;
                const auto children = node->children;
                for (const auto child_id : children) {
                    const auto* child = scene.getNodeById(child_id);
                    if (!child)
                        continue;
                    if (desired_uuids.contains(child->uuid)) {
                        self(self, child_id);
                    } else if (uuids_to_remove.contains(child->uuid)) {
                        if (subtree_contains_desired(subtree_contains_desired, child_id)) {
                            self(self, child_id);
                            scene.removeNodeById(child_id, true);
                        } else {
                            clearPlyPathsForSubtree(scene_, child_id);
                            scene.removeNodeById(child_id, false);
                        }
                    }
                }
            };

            std::vector<lfs::core::NodeId> whole_subtrees;
            const auto remove_whole_subtrees = [&] {
                scene.removeNodesById(whole_subtrees);
                whole_subtrees.clear();
            };
            for (const auto id : removal_roots) {
                if (!subtree_contains_desired(subtree_contains_desired, id)) {
                    clearPlyPathsForSubtree(scene_, id);
                    whole_subtrees.push_back(id);
                    continue;
                }
                remove_whole_subtrees();
                remove_exclusive_children(remove_exclusive_children, id);
                scene.removeNodeById(id, true);
            }
            remove_whole_subtrees();

            bool reinstates_payload = false;
            for (auto& prepared : restore_plan.nodes) {
                const auto& snapshot = *prepared.snapshot;
                reinstates_payload = reinstates_payload ||
                                     ((snapshot.camera || snapshot.keyframe) && scene.getNodeByUuid(snapshot.uuid));
                restorePreparedNode(scene_, prepared, desired.preserve_stream_frame_visibility);
            }
            // Cameras and keyframes are scene-graph state; announce the reinstated
            // nodes without marking a splat payload dirty.
            if (reinstates_payload)
                scene.notifyMutation(lfs::core::Scene::MutationType::NODE_ADDED);
            restoreSnapshotOrder(scene, desired);

            if (translates_selection) {
                scene.applyPerNodeSelectionSlices(selection_slices);
            }
        }
        scene.invalidateTransformCache();

        for (const auto& root : current.roots) {
            emitRemovedEvents(root);
        }
        const size_t total_gaussians = scene.getTotalGaussianCount();
        for (const auto& root : desired.roots) {
            emitAddedEvents(scene_, root, total_gaussians);
        }

        if (desired.context) {
            if (!desired.context->training_model_uuid.is_nil()) {
                assert(scene.getNodeByUuid(desired.context->training_model_uuid) &&
                       "prevalidated training-model UUID disappeared during restore");
                scene.setTrainingModelNode(desired.context->training_model_uuid);
            } else if (!documentTrainingModelUuid(scene).is_nil()) {
                scene.setTrainingModelNode(lfs::core::Uuid{});
            }
            scene_.setDatasetPath(desired.context->dataset_path, desired.context->colmap_from_scene);
            scene_.changeContentType(static_cast<SceneManager::ContentType>(desired.context->content_type));

            if (scene.getNodeCount() == 0 &&
                desired.context->content_type == static_cast<int>(SceneManager::ContentType::Empty)) {
                python::set_application_scene(&scene);
                SceneCleared{.from_history = true}.emit();
            } else {
                python::set_application_scene(&scene);
            }
        }

        scene_.pruneNodeSelection();
        if (desired.selected_node_uuids) {
            restoreNodeSelection(scene_, *desired.selected_node_uuids);
        } else if (desired.selected_node_names) {
            restoreNodeSelection(scene_, *desired.selected_node_names);
        }

        if (stateHasCamera(desired) || stateHasCamera(current)) {
            scene_.publishLiveCameraCount();
            if (desired.context && current.context)
                scene_.replayDatasetCameraMaskEdit(current.context->camera_masks, desired.context->camera_masks);
        }
        expected_topology_ =
            captureTopologyProof(scene, &desired);
        pending_hydration_nodes_ = std::move(restored_deferred);
        if (restore_plan.restores_deferred_payload) {
            if (auto* gui = services().guiOrNull(); gui && gui->getViewer() &&
                                                    gui->getViewer()->getSceneManager() == &scene_) {
                gui->getViewer()->recoverDeferredProjectPayloadsAfterUndo(
                    std::move(restored_deferred_uuids));
            }
        }
    }

    void SceneGraphPatchEntry::undo() {
        applyState(before_, after_);
    }

    void SceneGraphPatchEntry::redo() {
        // The source may have been recreated by an earlier redo.
        retainRemovedPlySources();
        applyState(after_, before_);
    }

    void SceneGraphPatchEntry::bindHydratedPayloadStorage(
        const std::span<const lfs::core::Uuid> node_uuids) {
        const auto& scene = scene_.getScene();
        for (const auto& uuid : node_uuids) {
            auto pending = pending_hydration_nodes_.find(uuid);
            const auto* node = scene.getNodeByUuid(uuid);
            if (pending == pending_hydration_nodes_.end() || !node ||
                node->payload_hydration != lfs::core::PayloadHydrationState::Loaded ||
                node->payload_diverged != pending->second.payload_diverged) {
                continue;
            }
            pending->second.storage_identity = payloadStorageIdentity(*node);
        }
    }

    size_t SceneGraphPatchEntry::estimatedBytes() const {
        size_t total = 0;
        for (const auto& root : before_.roots) {
            total += estimateSnapshotBytes(root);
        }
        for (const auto& root : after_.roots) {
            total += estimateSnapshotBytes(root);
        }
        return total;
    }

    UndoMemoryBreakdown SceneGraphPatchEntry::memoryBreakdown() const {
        UndoMemoryBreakdown total;
        for (const auto& root : before_.roots) {
            total += snapshotMemoryBreakdown(root);
        }
        for (const auto& root : after_.roots) {
            total += snapshotMemoryBreakdown(root);
        }
        if (before_.selected_node_names) {
            for (const auto& name : *before_.selected_node_names) {
                total.cpu_bytes += name.size();
            }
        }
        if (after_.selected_node_names) {
            for (const auto& name : *after_.selected_node_names) {
                total.cpu_bytes += name.size();
            }
        }
        if (before_.selected_node_uuids) {
            total.cpu_bytes += before_.selected_node_uuids->size() * sizeof(lfs::core::Uuid);
        }
        if (after_.selected_node_uuids) {
            total.cpu_bytes += after_.selected_node_uuids->size() * sizeof(lfs::core::Uuid);
        }
        if (before_.context) {
            total.cpu_bytes += before_.context->dataset_path.native().size() +
                               before_.context->training_model_node_name.size() +
                               sizeof(before_.context->training_model_uuid) + sizeof(int);
            for (const auto& mask : before_.context->camera_masks)
                total.cpu_bytes += sizeof(mask) + mask.camera.size() + mask.file.native().size();
        }
        if (after_.context) {
            total.cpu_bytes += after_.context->dataset_path.native().size() +
                               after_.context->training_model_node_name.size() +
                               sizeof(after_.context->training_model_uuid) + sizeof(int);
            for (const auto& mask : after_.context->camera_masks)
                total.cpu_bytes += sizeof(mask) + mask.camera.size() + mask.file.native().size();
        }
        return total;
    }

    void SceneGraphPatchEntry::offloadToCPU() {
        for (auto& root : before_.roots) {
            offloadSnapshot(root);
        }
        for (auto& root : after_.roots) {
            offloadSnapshot(root);
        }
    }

    void SceneGraphPatchEntry::restoreToPreferredDevice() {
        for (auto& root : before_.roots) {
            restoreSnapshot(root);
        }
        for (auto& root : after_.roots) {
            restoreSnapshot(root);
        }
    }

    UndoMetadata SceneGraphPatchEntry::metadata() const {
        return UndoMetadata{
            .id = "scene_graph.patch",
            .label = name_,
            .source = "core",
            .scope = "scene_graph",
        };
    }

    DirtyMask SceneGraphPatchEntry::dirtyFlags() const {
        DirtyMask flags = DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY;
        if (before_.selected_node_uuids || after_.selected_node_uuids ||
            before_.selected_node_names || after_.selected_node_names) {
            flags |= DirtyFlag::SELECTION;
        }
        if (before_.context || after_.context) {
            return DirtyFlag::ALL;
        }
        return flags;
    }

} // namespace lfs::vis::op
