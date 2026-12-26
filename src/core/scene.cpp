/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/scene.hpp"
#include "core/camera.hpp"
#include "core/camera_training.hpp"
#include "core/camera_views.hpp"
#include "core/collision.hpp"
#if LFS_HAS_CUDA
#include "core/cuda/memory_arena.hpp"
#endif
#include "core/cuda/sh_layout.cuh"
#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/events.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/scene_merge.hpp"
#include "core/sh_value_quant.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor_backend.hpp"
#include "core/tensor_completion.hpp"
#include "core/tensor_sh.hpp"
#include "core/transform_utils.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#if LFS_HAS_CUDA
#include <cuda_runtime.h>
#endif
#include <exception>
#include <filesystem>
#include <format>
#include <functional>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <numeric>
#include <ranges>
#include <set>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace lfs::core {

    struct CombinedModelBuildLifetimeRegistry {
        void retain(const SplatData* model) {
            std::lock_guard<std::mutex> lock(mutex);
            ++in_flight_models[model];
            retired_release_enabled = false;
        }

        void release(const SplatData* model) {
            std::vector<std::unique_ptr<SplatData>> retired;
            {
                std::lock_guard<std::mutex> lock(mutex);
                const auto it = in_flight_models.find(model);
                assert(it != in_flight_models.end());
                if (it != in_flight_models.end()) {
                    if (--it->second == 0) {
                        in_flight_models.erase(it);
                    }
                }
                releaseRetiredIfIdleLocked(retired);
            }
            retired.clear();
        }

        [[nodiscard]] std::unique_ptr<SplatData> retire(
            std::unique_ptr<SplatData> model) {
            if (!model) {
                return model;
            }

            std::lock_guard<std::mutex> lock(mutex);
            if (!in_flight_models.contains(model.get())) {
                return model;
            }
            retired_models.push_back(std::move(model));
            return nullptr;
        }

        void releaseRetiredAfterJoin() {
            std::vector<std::unique_ptr<SplatData>> retired;
            {
                std::lock_guard<std::mutex> lock(mutex);
                retired_release_enabled = true;
                releaseRetiredIfIdleLocked(retired);
            }
            retired.clear();
        }

    private:
        void releaseRetiredIfIdleLocked(
            std::vector<std::unique_ptr<SplatData>>& retired) {
            if (retired_release_enabled && in_flight_models.empty()) {
                retired.swap(retired_models);
            }
        }

        std::mutex mutex;
        std::unordered_map<const SplatData*, size_t> in_flight_models;
        std::vector<std::unique_ptr<SplatData>> retired_models;
        bool retired_release_enabled = false;
    };

    std::string makeUniqueNodeName(const std::unordered_set<std::string>& existing_names,
                                   const std::string_view base_name) {
        std::string unique_name(base_name);
        int counter = 2;
        while (existing_names.contains(unique_name)) {
            unique_name = std::string(base_name) + "_" + std::to_string(counter++);
        }
        return unique_name;
    }

    namespace {
        std::mutex combined_model_allocator_mutex;

        [[nodiscard]] SplatTensorAllocator serialize_combined_model_allocator(
            SplatTensorAllocator allocator) {
            if (!allocator) {
                return {};
            }
            return [allocator = std::move(allocator)](TensorShape shape,
                                                      const size_t capacity,
                                                      const DataType dtype,
                                                      const std::string_view name) {
                std::lock_guard<std::mutex> lock(combined_model_allocator_mutex);
                return allocator(std::move(shape), capacity, dtype, name);
            };
        }

        std::string makeUniqueNodeName(const std::unordered_map<std::string, NodeId>& existing_names,
                                       const std::string& base_name) {
            std::string unique_name = base_name;
            int counter = 2;
            while (existing_names.contains(unique_name)) {
                unique_name = base_name + "_" + std::to_string(counter++);
            }
            return unique_name;
        }

        bool commit_combined_model_q16(SplatData& model, const SplatTensorAllocator& alloc) {
            model.set_tensor_allocator(alloc);
            return alloc && sh_value_quant::enabled() && model.apply_shN_value_quant();
        }

        void order_combined_build_outputs(Scene::CombinedModelBuild& build) {
            if (!build.model)
                return;
            const auto& model = *build.model;
            const Tensor* tensors[] = {
                &model.means_raw(), &model.sh0_raw(), &model.shN_raw(),
                &model.shN_value_bounds(), &model.scaling_raw(), &model.rotation_raw(),
                &model.opacity_raw(), model.has_deleted_mask() ? &model.deleted() : nullptr,
                build.transform_indices.get(), build.visible_selection_indices.get()};
            build.completion = std::make_shared<TensorCompletion>(tensors);
        }

        void settle_failed_combined_build(const std::vector<Scene::CombinedModelBuildInput>& inputs) {
            TensorCompletion completion;
            for (const auto& input : inputs) {
                if (input.model) {
                    if (const auto backend = gpu_backend_of(input.model->means_raw()))
                        completion.include(*backend);
                }
            }
        }

        // Mirrors the camera's image/mask/depth paths onto its node; returns whether any changed.
        bool syncCameraNodeAssetPaths(SceneNode& node) {
            std::string next_image = lfs::core::path_to_utf8(node.camera->image_path());
            std::string next_mask = lfs::core::path_to_utf8(node.camera->mask_path());
            std::string next_depth = lfs::core::path_to_utf8(node.camera->depth_path());
            bool changed = false;
            if (node.image_path != next_image) {
                node.image_path = std::move(next_image);
                changed = true;
            }
            if (node.mask_path != next_mask) {
                node.mask_path = std::move(next_mask);
                changed = true;
            }
            if (node.depth_path != next_depth) {
                node.depth_path = std::move(next_depth);
                changed = true;
            }
            return changed;
        }
    } // namespace

    SceneNode::SceneNode(Scene* scene) : scene_(scene) {
        initObservables(scene);
    }

    void SceneNode::initObservables(Scene* scene) {
        scene_ = scene;
        if (!scene_)
            return;

        const std::string owner_id = "node:" + name;
        local_transform.setPropertyPath(owner_id, "transform");
        visible.setPropertyPath(owner_id, "visible");
        locked.setPropertyPath(owner_id, "locked");

        local_transform.setCallback([this] {
            if (external_preview_)
                local_transform.setQuiet(external_transform_);
            if (scene_) {
                scene_->markTransformDirty(id);
                scene_->notifyMutation(Scene::MutationType::TRANSFORM_CHANGED, transient || external_preview_);
            }
        });
        visible.setCallback([this] {
            if (scene_) {
                scene_->notifyMutation(Scene::MutationType::VISIBILITY_CHANGED, transient || external_preview_);
            }
        });
        // Locking is scene-graph state; MODEL_CHANGED would mark the splat payload dirty.
        locked.setCallback([this] {
            if (external_preview_)
                locked.setQuiet(true);
            if (scene_) {
                scene_->notifyMutation(Scene::MutationType::TRANSFORM_CHANGED, transient || external_preview_);
            }
        });
    }

    Scene::Scene()
        : combined_model_lifetime_(
              std::make_shared<CombinedModelBuildLifetimeRegistry>()) {
        addSelectionGroup("Group 1", glm::vec3(0.0f));
    }

    Scene::~Scene() {
        // The worker only captures source-model handles and publishes through
        // the build mutex, but its completion/result still refer to members of
        // this Scene. Join and drain it before member destruction begins.
        if (combined_model_build_thread_ && combined_model_build_thread_->joinable()) {
            combined_model_build_thread_->join();
        }
        pollCombinedModelBuild();
        if (combined_model_lifetime_) {
            for (auto& node : nodes_) {
                if (node && node->model) {
                    (void)retireCombinedModelIfInFlight(std::move(node->model));
                }
            }
            combined_model_lifetime_->releaseRetiredAfterJoin();
        }
    }

    Scene::Scene(RestoreStageTag, Scene& target) noexcept
        : combined_model_lifetime_(
              std::make_shared<CombinedModelBuildLifetimeRegistry>()),
          restore_target_(&target),
          restore_staging_(true) {}

    void Scene::notifyMutation(MutationType type, const bool transient) {
        if (restore_staging_) {
            return;
        }
        if (type == MutationType::MODEL_CHANGED && !transient && transient_transaction_depth_ == 0)
            collision_content_generation_.fetch_add(1, std::memory_order_release);
        pending_mutations_ |= static_cast<uint32_t>(type);
        pending_document_change_ |= !transient && transient_transaction_depth_ == 0;

        if (type == MutationType::NODE_ADDED ||
            type == MutationType::NODE_REMOVED ||
            type == MutationType::NODE_REPARENTED ||
            type == MutationType::CLEARED) {
            ++camera_list_generation_;
        }

        if (type == MutationType::NODE_ADDED ||
            type == MutationType::NODE_REMOVED ||
            type == MutationType::MODEL_CHANGED ||
            type == MutationType::CLEARED) {
            std::unique_lock lock(selection_mutex_);
            selected_count_valid_ = false;
        }

        switch (type) {
        case MutationType::TRANSFORM_CHANGED:
            invalidateTransformCache();
            break;
        case MutationType::VISIBILITY_CHANGED:
            if (isConsolidated() || (model_cache_valid_.load(std::memory_order_acquire) &&
                                     cached_combined_ && cached_combined_includes_hidden_))
                invalidateTransformCache();
            else
                invalidateCache();
            break;
        case MutationType::SELECTION_CHANGED:
            ++selection_generation_;
            break;
        case MutationType::CAMERA_IMAGE_AVAILABILITY_CHANGED:
            break;
        default:
            invalidateCache();
            break;
        }

        switch (type) {
        case MutationType::NODE_ADDED:
        case MutationType::NODE_REMOVED:
        case MutationType::MODEL_CHANGED:
            if (transient_transaction_depth_ > 0) {
                pending_selection_resize_ = true;
                break;
            }
            resizeSelectionIfSizeMismatch(
                SelectionDomain::Splat,
                currentSelectionCapacity(SelectionDomain::Splat));
            resizeSelectionIfSizeMismatch(
                SelectionDomain::PointCloud,
                currentSelectionCapacity(SelectionDomain::PointCloud));
            break;
        default:
            break;
        }

        if (transaction_depth_ == 0) {
            flushMutations();
        }
    }

    void Scene::flushMutations() {
        if (pending_selection_resize_) {
            pending_selection_resize_ = false;
            resizeSelectionIfSizeMismatch(SelectionDomain::Splat, currentSelectionCapacity(SelectionDomain::Splat));
            resizeSelectionIfSizeMismatch(SelectionDomain::PointCloud, currentSelectionCapacity(SelectionDomain::PointCloud));
        }
        if (pending_mutations_ == 0)
            return;
        const uint32_t mutations = pending_mutations_;
        const bool document_changed = pending_document_change_;
        pending_mutations_ = 0;
        pending_document_change_ = false;
        events::state::SceneChanged{.mutation_flags = mutations, .document_changed = document_changed}.emit();
    }

    Scene::Transaction::Transaction(Scene& scene, const bool transient) : scene_(scene), transient_(transient) {
        ++scene_.transaction_depth_;
        if (transient_)
            ++scene_.transient_transaction_depth_;
    }

    Scene::Transaction::~Transaction() {
        assert(scene_.transaction_depth_ > 0);
        if (transient_)
            --scene_.transient_transaction_depth_;
        if (--scene_.transaction_depth_ == 0) {
            scene_.flushMutations();
        }
    }

    static glm::vec3 computeCentroid(const lfs::core::SplatData* model) {
        if (!model || model->size() == 0) {
            return glm::vec3(0.0f);
        }
        const auto& means = model->means_raw();
        if (!means.is_valid() || means.size(0) == 0) {
            return glm::vec3(0.0f);
        }
        const auto centroid_tensor = means.mean({0}, false);
        glm::vec3 result(
            centroid_tensor.slice(0, 0, 1).item<float>(),
            centroid_tensor.slice(0, 1, 2).item<float>(),
            centroid_tensor.slice(0, 2, 3).item<float>());
        if (std::isnan(result.x) || std::isnan(result.y) || std::isnan(result.z)) {
            return glm::vec3(0.0f);
        }
        return result;
    }

    NodeId Scene::insertNode(
        std::unique_ptr<SceneNode> node,
        const bool allow_duplicate_name,
        const std::optional<NodeId> preferred_id, Uuid* inserted_uuid) {
        if (!node) {
            LOG_WARN("Cannot add null scene node");
            return NULL_NODE;
        }
        if (const auto* parent = getNodeById(node->parent_id);
            parent && parent->isExternalPreview() && !node->isExternalPreview())
            return NULL_NODE;
        if (node->name.empty()) {
            LOG_WARN("Cannot add node with empty name");
            return NULL_NODE;
        }
        if (!allow_duplicate_name && name_to_id_.contains(node->name)) {
            LOG_WARN("Cannot add duplicate node '{}'", node->name);
            return NULL_NODE;
        }
        if (node->parent_id != NULL_NODE && !getNodeById(node->parent_id)) {
            LOG_WARN("Cannot add node '{}': parent id {} does not exist", node->name, node->parent_id);
            return NULL_NODE;
        }
        if (node->parent_id != NULL_NODE) {
            const auto* parent = getNodeById(node->parent_id);
            if (!parent || !isSceneNodeParentCompatible(parent->type, node->type)) {
                LOG_WARN("Cannot add node '{}': parent is incompatible", node->name);
                return NULL_NODE;
            }
        }

        const bool minted_uuid = node->uuid.is_nil();
        if (minted_uuid) {
            node->uuid = generate_uuid_v4();
        }
        if (uuid_to_id_.contains(node->uuid)) {
            LOG_ERROR("Cannot add node '{}': duplicate live UUID {}", node->name, node->uuid.to_string());
            assert(!minted_uuid && "UUIDv4 mint collided with a live scene node");
            return NULL_NODE;
        }
        assert(!node->uuid.is_nil());

        if (consolidated_ && node->type == NodeType::SPLAT) {
            LOG_DEBUG("Adding splat node invalidates consolidation");
            consolidated_ = false;
            consolidated_node_slots_.clear();
            ++consolidated_generation_;
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
            single_node_model_ = nullptr;
        }

        const NodeId id = preferred_id && *preferred_id >= 0 && !id_to_index_.contains(*preferred_id)
                              ? *preferred_id
                              : next_node_id_++;
        if (id >= next_node_id_)
            next_node_id_ = id + 1;
        node->id = id;
        const NodeId parent_id = node->parent_id;
        const std::string name = node->name;

        if (parent_id != NULL_NODE) {
            auto* parent = getNodeById(parent_id);
            assert(parent);
            parent->children.push_back(id);
        }

        id_to_index_[id] = nodes_.size();
        name_to_id_.try_emplace(name, id);
        const auto [uuid_it, uuid_inserted] = uuid_to_id_.emplace(node->uuid, id);
        (void)uuid_it;
        assert(uuid_inserted);
        node->initObservables(restore_target_ ? restore_target_ : this);
        nodes_.push_back(std::move(node));
        // Mutation notifications may allocate selection masks or invoke observers.
        // Publish identity first so a provisional import can roll back on failure.
        if (inserted_uuid)
            *inserted_uuid = nodes_.back()->uuid;
        notifyMutation(MutationType::NODE_ADDED);
        return id;
    }

    std::optional<std::string_view> Scene::cameraRemovalError(const NodeId id) const {
        const auto* node = getNodeById(id);
        if (node && node->camera && node->camera->capture_seconds())
            return "Remove the camera group to remove its temporal observations.";
        return std::nullopt;
    }

    void Scene::removeNode(std::string name, const bool keep_children) {
        removeNodeById(getNodeIdByName(name), keep_children);
    }

    void Scene::removeNodeById(const NodeId id, const bool keep_children) {
        if (id != NULL_NODE && hasExternalPreview(id))
            return;
        if (cameraRemovalError(id))
            return;
        if (!getNodeById(id)) {
            return;
        }

        bool removes_splat_range = false;
        bool removes_point_cloud_range = false;
        bool all_removed_transient = true;
        std::vector<NodeId> pending{id};
        while (!pending.empty()) {
            const NodeId current_id = pending.back();
            pending.pop_back();
            const auto* current = getNodeById(current_id);
            if (!current) {
                continue;
            }
            if (!current->transient) {
                all_removed_transient = false;
            }
            if (current->type == NodeType::SPLAT &&
                current->gaussian_count.load(std::memory_order_acquire) > 0) {
                removes_splat_range = true;
            }
            if (current->type == NodeType::POINTCLOUD &&
                current->point_cloud &&
                current->point_cloud->size() > 0) {
                removes_point_cloud_range = true;
            }
            if (!keep_children) {
                pending.insert(pending.end(), current->children.begin(), current->children.end());
            }
        }

        // The caller may already have detached the node's models, so the removal
        // must complete: a selection that cannot be mapped is cleared instead.
        const auto capture_or_clear = [this](const SelectionDomain domain) {
            try {
                return capturePerNodeSelectionSlices(domain);
            } catch (const SelectionTopologyError& error) {
                LOG_WARN("Clearing the selection while removing a node: {}", error.what());
                return PerNodeSelectionSlices{};
            }
        };

        std::optional<Transaction> transient_tx;
        if (all_removed_transient) {
            transient_tx.emplace(*this, true);
        }
        std::optional<PerNodeSelectionSlices> splat_selection_slices;
        std::optional<PerNodeSelectionSlices>
            point_cloud_selection_slices;
        if (removes_splat_range) {
            splat_selection_slices = capture_or_clear(SelectionDomain::Splat);
        }
        if (removes_point_cloud_range) {
            point_cloud_selection_slices = capture_or_clear(SelectionDomain::PointCloud);
        }

        removeNodeInternal(id, keep_children);

        const auto remove_dead_slices =
            [this](PerNodeSelectionSlices& slices) {
                std::erase_if(slices, [this](const auto& item) {
                    return getNodeIdByUuid(item.first) ==
                           NULL_NODE;
                });
            };
        if (splat_selection_slices) {
            remove_dead_slices(*splat_selection_slices);
            applyPerNodeSelectionSlices(
                SelectionDomain::Splat,
                *splat_selection_slices);
        }
        if (point_cloud_selection_slices) {
            remove_dead_slices(*point_cloud_selection_slices);
            applyPerNodeSelectionSlices(
                SelectionDomain::PointCloud,
                *point_cloud_selection_slices);
        }
    }

    std::vector<std::pair<lfs::core::Uuid, std::unique_ptr<lfs::core::SplatData>>> Scene::detachSplatModelsForRemoval(
        const NodeId root_id,
        const bool keep_children) {
        if (hasExternalPreview(root_id))
            return {};
        std::vector<std::pair<lfs::core::Uuid, std::unique_ptr<lfs::core::SplatData>>> detached;

        if (root_id == NULL_NODE) {
            return detached;
        }

        std::vector<NodeId> pending{root_id};
        while (!pending.empty()) {
            const NodeId id = pending.back();
            pending.pop_back();

            auto* node = getNodeById(id);
            if (!node) {
                continue;
            }

            if (node->model) {
                if (auto model = retireCombinedModelIfInFlight(
                        std::move(node->model))) {
                    detached.emplace_back(node->uuid, std::move(model));
                }
            }

            if (!keep_children) {
                pending.insert(pending.end(), node->children.begin(), node->children.end());
            }
        }

        if (!detached.empty()) {
            invalidateCache();
            single_node_model_ = nullptr;
        }
        return detached;
    }

    void Scene::removeNodeInternal(const NodeId id, const bool keep_children) {
        if (id == NULL_NODE)
            return;

        auto idx_it = id_to_index_.find(id);
        if (idx_it == id_to_index_.end())
            return;
        SceneNode* node = nodes_[idx_it->second].get();
        const NodeId parent_id = node->parent_id;

        if (parent_id != NULL_NODE) {
            if (auto* parent = getNodeById(parent_id)) {
                auto& children = parent->children;
                children.erase(std::remove(children.begin(), children.end(), id), children.end());
            }
        }

        if (keep_children) {
            for (const NodeId child_id : node->children) {
                if (auto* child = getNodeById(child_id)) {
                    child->parent_id = parent_id;
                    child->transform_dirty = true;
                    if (parent_id != NULL_NODE) {
                        if (auto* new_parent = getNodeById(parent_id)) {
                            new_parent->children.push_back(child_id);
                        }
                    }
                }
            }
        } else {
            const std::vector<NodeId> children_copy = node->children;
            for (const NodeId child_id : children_copy) {
                removeNodeInternal(child_id, false);
            }
        }

        idx_it = id_to_index_.find(id);
        if (idx_it == id_to_index_.end())
            return;
        const size_t removed_index = idx_it->second;
        node = nodes_[removed_index].get();

        // A worker may still be reading this model through a captured alias.
        // Keep it owned by the Scene until pollCombinedModelBuild() has joined
        // the worker and drained its input aliases.
        (void)retireCombinedModelIfInFlight(std::move(node->model));

        const std::string name_copy = node->name;
        const Uuid uuid_copy = node->uuid;
        const bool removed_transient = node->transient;
        const bool removed_training_model = (training_model_uuid_ == uuid_copy);

        removeConsolidatedNodeData(id);

        const auto name_it = name_to_id_.find(name_copy);
        assert(name_it != name_to_id_.end());
        if (name_it != name_to_id_.end() && name_it->second == id) {
            name_to_id_.erase(name_it);
        }
        const size_t erased_uuids = uuid_to_id_.erase(uuid_copy);
        assert(erased_uuids == 1);
        static_cast<void>(erased_uuids);
        id_to_index_.erase(id);
        nodes_.erase(nodes_.begin() + static_cast<ptrdiff_t>(removed_index));
        if (!name_to_id_.contains(name_copy)) {
            const auto replacement = std::ranges::find(
                nodes_, name_copy,
                [](const std::unique_ptr<SceneNode>& candidate) {
                    return candidate->name;
                });
            if (replacement != nodes_.end()) {
                name_to_id_.emplace(name_copy, (*replacement)->id);
            }
        }
        invalidateCache();
        single_node_model_ = nullptr;
        if (!consolidated_) {
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
        }

        for (auto& [node_id, index] : id_to_index_) {
            if (index > removed_index)
                --index;
        }

        if (removed_training_model ||
            (!training_model_uuid_.is_nil() && getNodeByUuid(training_model_uuid_) == nullptr)) {
            training_model_uuid_ = {};
            training_model_node_.clear();
        }

        const bool has_point_cloud_nodes = std::any_of(
            nodes_.begin(), nodes_.end(),
            [](const std::unique_ptr<SceneNode>& n) { return n->type == NodeType::POINTCLOUD && n->point_cloud; });
        if (!has_point_cloud_nodes) {
            initial_point_cloud_.reset();
        }

        notifyMutation(MutationType::NODE_REMOVED, removed_transient);
        if (!name_copy.empty()) {
            LOG_DEBUG("Removed node '{}'{}", name_copy, keep_children ? " (children kept)" : "");
        }
    }

    void Scene::replaceNodeModel(const std::string& name, std::unique_ptr<lfs::core::SplatData> model) {
        if (const auto* node = getNode(name); node && node->isExternalPreview())
            return;
        if (!model) {
            LOG_WARN("replaceNodeModel: model for node '{}' is null", name);
            return;
        }

        auto* node = getMutableNode(name);
        if (node) {
            if (node->type != NodeType::SPLAT) {
                LOG_WARN("replaceNodeModel: node '{}' is not a splat node", name);
                return;
            }

            if (consolidated_) {
                consolidated_ = false;
                consolidated_node_slots_.clear();
                ++consolidated_generation_;
            }
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
            single_node_model_ = nullptr;

            const size_t gaussian_count = static_cast<size_t>(model->size());
            const glm::vec3 centroid = computeCentroid(model.get());
            LOG_DEBUG("replaceNodeModel '{}': {} -> {} gaussians",
                      name,
                      node->gaussian_count.load(std::memory_order_acquire),
                      gaussian_count);
            auto previous = retireCombinedModelIfInFlight(std::move(node->model));
            node->model = std::move(model);
            // `previous` is empty when it was parked for an in-flight worker;
            // otherwise its normal scope lifetime releases it here.
            previous.reset();
            node->gaussian_count.store(gaussian_count, std::memory_order_release);
            node->centroid = centroid;
            node->payload_hydration = PayloadHydrationState::Loaded;
            notifyMutation(MutationType::MODEL_CHANGED);
        } else {
            LOG_WARN("replaceNodeModel: node '{}' not found", name);
        }
    }

    void Scene::replaceNodePointCloud(const std::string& name,
                                      std::shared_ptr<PointCloud> point_cloud) {
        auto* node = getMutableNode(name);
        if (!node || node->type != NodeType::POINTCLOUD || !point_cloud)
            return;
        node->point_cloud_revision->fetch_add(1, std::memory_order_release);
        const auto count = point_cloud->size();
        const auto slices = capturePerNodeSelectionSlices(SelectionDomain::PointCloud);
        node->point_cloud = std::move(point_cloud);
        node->gaussian_count.store(count, std::memory_order_release);
        node->payload_hydration = PayloadHydrationState::Loaded;
        notifyMutation(MutationType::MODEL_CHANGED);
        auto preserved = slices;
        preserved.erase(node->uuid);
        applyPerNodeSelectionSlices(SelectionDomain::PointCloud, preserved);
    }

    Scene::PointCloudRetirement Scene::publishNodePointCloud(
        const Uuid& uuid, std::shared_ptr<PointCloud> point_cloud, const glm::vec3 centroid,
        std::shared_ptr<PointCloud> merged) {
        auto* node = getNodeByUuid(uuid);
        if (!node || node->type != NodeType::POINTCLOUD || !point_cloud)
            throw std::runtime_error("Point-cloud target no longer exists");
        Transaction transaction(*this);
        PointCloudRetirement previous;
        previous.cloud = std::exchange(node->point_cloud, std::move(point_cloud));
        node->point_cloud_revision->fetch_add(1, std::memory_order_release);
        previous.evaluated = std::move(node->evaluated_point_cloud);
        previous.merged = std::move(prepared_point_cloud_render_);
        if (initial_point_cloud_ == previous.cloud)
            initial_point_cloud_ = node->point_cloud;
        node->gaussian_count.store(node->point_cloud->size(), std::memory_order_release);
        node->centroid = centroid;
        node->payload_hydration = PayloadHydrationState::Loaded;
        {
            std::unique_lock lock(selection_mutex_);
            previous.selection = std::move(point_cloud_selection_mask_);
            has_point_cloud_selection_ = false;
            selection_group_counts_dirty_ = true;
        }
        point_cloud_modified_ = true;
        notifyMutation(MutationType::SELECTION_CHANGED);
        notifyMutation(MutationType::MODEL_CHANGED);
        prepared_point_cloud_render_ = std::move(merged);
        prepared_point_cloud_render_generation_ = renderGeneration();
        return previous;
    }

    void Scene::replaceNodeMesh(const std::string& name, std::shared_ptr<MeshData> mesh) {
        auto* node = getMutableNode(name);
        if (!node || node->type != NodeType::MESH || !mesh)
            return;
        node->gaussian_count.store(static_cast<size_t>(mesh->vertex_count()),
                                   std::memory_order_release);
        node->mesh = std::move(mesh);
        node->payload_hydration = PayloadHydrationState::Loaded;
        notifyMutation(MutationType::MODEL_CHANGED);
    }

    std::unique_ptr<lfs::core::SplatData> Scene::swapNodeModel(
        const std::string& name, std::unique_ptr<lfs::core::SplatData> model) {
        auto* node = getMutableNode(name);
        if (node && node->isExternalPreview())
            return model;
        if (!node) {
            LOG_WARN("swapNodeModel: node '{}' not found", name);
            return model;
        }

        const glm::vec3 centroid = model ? computeCentroid(model.get()) : node->centroid;
        return swapNodeModelInternal(*node, std::move(model), centroid);
    }

    std::unique_ptr<SplatData> Scene::swapNodeModelInternal(
        SceneNode& target, std::unique_ptr<SplatData> model, const glm::vec3& centroid) {
        auto* node = &target;
        const size_t gaussian_count = model ? static_cast<size_t>(model->size()) : 0;
        if (single_node_model_ == node->model.get()) {
            // The caller owns the previous model from here on and may release it.
            single_node_model_ = nullptr;
        }
        auto previous = retireCombinedModelIfInFlight(std::move(node->model));
        node->model = std::move(model);
        node->gaussian_count.store(gaussian_count, std::memory_order_release);
        node->centroid = centroid;
        node->payload_hydration =
            node->model ? PayloadHydrationState::Loaded
                        : PayloadHydrationState::Unloaded;
        notifyMutation(MutationType::MODEL_CHANGED);
        return previous;
    }

    NodeId Scene::addExternalPreview(const std::string& name, const std::string& model_name) {
        if (name.empty() || model_name.empty())
            return NULL_NODE;
        Transaction transaction(*this, true);
        const auto id = addGroup(makeUniqueNodeName(name_to_id_, name));
        if (id == NULL_NODE)
            return id;
        const auto child = addSplatPlaceholder(makeUniqueNodeName(name_to_id_, model_name), id);
        for (const auto owned : {id, child}) {
            auto* node = getNodeById(owned);
            assert(node);
            node->transient = node->external_preview_ = true;
            node->locked.setQuiet(true);
        }
        return id;
    }

    bool Scene::hasExternalPreview(const NodeId root) const {
        if (root == NULL_NODE)
            return std::ranges::any_of(nodes_, [](const auto& node) { return node->isExternalPreview(); });
        std::vector<NodeId> pending{root};
        while (!pending.empty()) {
            const auto* node = getNodeById(pending.back());
            pending.pop_back();
            if (!node)
                continue;
            if (node->isExternalPreview())
                return true;
            pending.insert(pending.end(), node->children.begin(), node->children.end());
        }
        return false;
    }

    std::unique_ptr<SplatData> Scene::updateExternalPreview(
        const Uuid& uuid, std::unique_ptr<SplatData> model,
        const glm::mat4& transform, const glm::vec3& centroid) {
        Transaction transaction(*this, true);
        const auto* root = getNodeByUuid(uuid);
        if (!root || !root->isExternalPreview() || root->type != NodeType::GROUP)
            return model;
        const auto found = std::ranges::find_if(root->children, [this](const auto id) {
            const auto* child = getNodeById(id);
            return child && child->isExternalPreview() && child->type == NodeType::SPLAT;
        });
        if (found == root->children.end())
            return model;
        auto* node = getNodeById(*found);
        node->external_transform_ = transform;
        node->local_transform.setQuiet(transform);
        markTransformDirty(node->id);
        notifyMutation(MutationType::TRANSFORM_CHANGED);
        if (!model)
            return nullptr;
        const auto selection = hasSelection() && node->gaussian_count.load(std::memory_order_acquire) != model->size()
                                   ? capturePerNodeSelectionSlices()
                                   : PerNodeSelectionSlices{};
        auto previous = swapNodeModelInternal(*node, std::move(model), centroid);
        if (!selection.empty())
            applyPerNodeSelectionSlices(selection);
        return previous;
    }

    bool Scene::updateExternalPreviewCameras(
        const Uuid& uuid, const std::string& group_name, std::vector<ExternalPreviewCamera>& cameras) {
        if (group_name.empty() || std::ranges::any_of(cameras, [](const auto& entry) { return !entry.camera; }))
            return false;
        const auto* root = getNodeByUuid(uuid);
        if (!root || !root->isExternalPreview() || root->type != NodeType::GROUP)
            return false;
        const auto root_id = root->id;
        NodeId group_id = NULL_NODE;
        for (const auto id : root->children) {
            if (const auto* child = getNodeById(id); child && child->type == NodeType::CAMERA_GROUP)
                group_id = id;
        }
        Transaction transaction(*this, true);
        if (group_id == NULL_NODE) {
            auto group = std::make_unique<SceneNode>();
            group->parent_id = root_id;
            group->type = NodeType::CAMERA_GROUP;
            group->name = makeUniqueNodeName(name_to_id_, group_name);
            group->transient = group->external_preview_ = true;
            group->locked.setQuiet(true);
            group_id = insertNode(std::move(group));
        }
        auto* group = getNodeById(group_id);
        if (!group)
            return false;
        const auto previous = group->children;
        std::vector<ExternalPreviewCamera> retired;
        retired.reserve(previous.size());
        std::unordered_set<NodeId> removed;
        for (size_t i = cameras.size(); i < previous.size(); ++i) {
            const auto id = previous[i];
            auto* node = getNodeById(id);
            assert(node && node->type == NodeType::CAMERA && node->isExternalPreview());
            retired.push_back({std::move(node->camera), node->local_transform.get()});
            name_to_id_.erase(node->name);
            uuid_to_id_.erase(node->uuid);
            removed.insert(id);
        }
        if (!removed.empty()) {
            std::erase_if(nodes_, [&](const auto& node) { return removed.contains(node->id); });
            for (size_t i = 0; i < nodes_.size(); ++i)
                id_to_index_[nodes_[i]->id] = i;
            for (const auto id : removed)
                id_to_index_.erase(id);
            group->children.resize(cameras.size());
            notifyMutation(MutationType::NODE_REMOVED);
        }
        for (size_t i = 0; i < cameras.size(); ++i) {
            auto& entry = cameras[i];
            if (i < previous.size()) {
                auto* node = getNodeById(previous[i]);
                assert(node && node->type == NodeType::CAMERA && node->isExternalPreview());
                entry.camera->_uid = node->camera_uid;
                retired.push_back({std::exchange(node->camera, std::move(entry.camera)), node->local_transform.get()});
                node->external_transform_ = entry.transform;
                node->local_transform.setQuiet(entry.transform);
                markTransformDirty(node->id);
            } else {
                auto node = std::make_unique<SceneNode>();
                node->parent_id = group_id;
                node->type = NodeType::CAMERA;
                node->name = makeUniqueNodeName(name_to_id_, entry.camera->image_name());
                node->camera_uid = entry.camera->uid();
                node->camera = std::move(entry.camera);
                node->external_transform_ = entry.transform;
                node->local_transform.setQuiet(entry.transform);
                node->training_enabled = false;
                node->transient = node->external_preview_ = true;
                node->locked.setQuiet(true);
                (void)insertNode(std::move(node));
            }
        }
        group->gaussian_count.store(cameras.size(), std::memory_order_release);
        {
            // Drop cache references while the returned retirement batch still
            // owns the old cameras, so a later UI lookup cannot destroy them.
            std::lock_guard lock(camera_cache_mutex_);
            cached_all_cameras_.reset();
            cached_visible_cameras_.reset();
        }
        cameras = std::move(retired); // The upload owner reclaims GPU resources on its worker.
        ++camera_list_generation_;
        notifyMutation(MutationType::TRANSFORM_CHANGED);
        return true;
    }

    std::pair<std::unique_ptr<SplatData>, std::vector<Scene::ExternalPreviewCamera>>
    Scene::removeExternalPreview(const Uuid& uuid) {
        std::unique_ptr<SplatData> model;
        std::vector<ExternalPreviewCamera> cameras;
        Transaction transaction(*this, true);
        if (const auto* node = getNodeByUuid(uuid); node && node->isExternalPreview() && node->type == NodeType::GROUP) {
            auto selection = hasSelection() ? capturePerNodeSelectionSlices() : PerNodeSelectionSlices{};
            for (const auto id : node->children) {
                auto* child = getNodeById(id);
                if (child->type == NodeType::SPLAT)
                    model = retireCombinedModelIfInFlight(std::move(child->model));
                else if (child->type == NodeType::CAMERA_GROUP)
                    updateExternalPreviewCameras(uuid, child->name, cameras);
            }
            removeNodeInternal(node->id, false);
            std::erase_if(selection, [this](const auto& item) { return getNodeIdByUuid(item.first) == NULL_NODE; });
            if (!selection.empty())
                applyPerNodeSelectionSlices(selection);
        }
        return {std::move(model), std::move(cameras)};
    }

    bool Scene::setPayloadHydrationState(
        const Uuid& uuid,
        const PayloadHydrationState state) {
        const auto id = getNodeIdByUuid(uuid);
        const auto found = id_to_index_.find(id);
        if (found == id_to_index_.end()) {
            return false;
        }
        auto& node = nodes_[found->second];
        if (node->payload_hydration == state) {
            return true;
        }
        node->payload_hydration = state;
        notifyMutation(MutationType::MODEL_CHANGED);
        return true;
    }

    void Scene::setNodeVisibility(const std::string& name, const bool visible) {
        auto it = name_to_id_.find(name);
        if (it != name_to_id_.end()) {
            setNodeVisibility(it->second, visible);
        }
    }

    void Scene::setNodeVisibility(const NodeId id, const bool visible) {
        const auto idx_it = id_to_index_.find(id);
        if (idx_it == id_to_index_.end())
            return;

        SceneNode* node = nodes_[idx_it->second].get();
        node->visible.set(visible, false);
    }

    void Scene::setNodeLocked(const std::string& name, const bool locked) {
        if (const auto* node = getNode(name); node && node->isExternalPreview())
            return;
        auto* node = getMutableNode(name);
        if (node) {
            node->locked.set(locked, false);
        }
    }

    void Scene::setNodeTransform(const std::string& name, const glm::mat4& transform) {
        setNodeTransform(getNodeIdByName(name), transform);
    }

    void Scene::setNodeTransform(const NodeId id, const glm::mat4& transform) {
        auto* node = getNodeById(id);
        if (node && !isNodeEffectivelyLocked(id)) {
            node->local_transform.set(transform, false);
            invalidateTransformCache();
        } else if (node) {
            LOG_WARN("Cannot transform '{}': node is locked", node->name);
        }
    }

    glm::mat4 Scene::getNodeTransform(const std::string& name) const {
        return getNodeTransform(getNodeIdByName(name));
    }

    glm::mat4 Scene::getNodeTransform(const NodeId id) const {
        const auto* node = getNodeById(id);
        return node ? glm::mat4(node->local_transform) : glm::mat4(1.0f);
    }

    void Scene::clear(const bool internal_import) {
        point_cloud_update_epoch_->fetch_add(1, std::memory_order_release);
        prepared_point_cloud_render_.reset();
        ++collision_scene_epoch_;
        if (!internal_import)
            events::state::SceneReplacing{.scene = this}.emit();
        Transaction txn(*this);
        preserve_source_models_ = false;
        setTemporalCameraFrame(std::nullopt);

        for (auto& node : nodes_) {
            if (node && node->model) {
                (void)retireCombinedModelIfInFlight(std::move(node->model));
            }
        }
        nodes_.clear();
        id_to_index_.clear();
        name_to_id_.clear();
        uuid_to_id_.clear();
        {
            std::lock_guard lock(camera_cache_mutex_);
            cached_all_cameras_.reset();
            cached_visible_cameras_.reset();
        }

        cached_combined_.reset();
        cached_combined_includes_hidden_ = false;
        // The alias points into a node model released above; peekCombinedModel() must not
        // hand it to count queries (selection read a freed SplatData here).
        single_node_model_ = nullptr;
        cached_transform_indices_.reset();
        cached_visible_selection_indices_.reset();
        invalidateVisibleSelectionMaskCache();
        cached_transforms_.clear();
        model_cache_valid_.store(false, std::memory_order_release);
        transform_cache_valid_.store(false, std::memory_order_release);
        consolidated_ = false;
        consolidated_node_slots_.clear();
        ++consolidated_generation_;

        resetSelectionState();

        initial_point_cloud_.reset();
        scene_center_ = {};
        training_data_origin_ = glm::vec3{0.0f};
        images_have_alpha_ = false;
        point_cloud_modified_ = false;
        training_model_uuid_ = {};
        training_model_node_.clear();

#if LFS_HAS_CUDA
        if (gpu_backend_live(GpuBackend::CUDA)) {
            cudaDeviceSynchronize();
            lfs::core::Tensor::trim_memory_pool();
            // get_arena() would create the arena; only reset one that already exists.
            if (auto* arena = lfs::core::GlobalArenaManager::instance().try_get_arena()) {
                arena->full_reset();
            }
        }
#else
        if (gpu_backend_live(GpuBackend::Vulkan)) {
            lfs::core::Tensor::trim_memory_pool();
        }
#endif

        notifyMutation(MutationType::CLEARED);
    }

    std::pair<std::string, std::string> Scene::cycleVisibilityWithNames() {
        static constexpr std::pair<const char*, const char*> EMPTY_PAIR = {"", ""};

        if (nodes_.size() <= 1) {
            return EMPTY_PAIR;
        }

        Transaction txn(*this);
        std::string hidden_name, shown_name;

        const auto has_ancestor = [this](const NodeId node_id, const NodeId ancestor_id) {
            const auto* node = getNodeById(node_id);
            while (node && node->parent_id != NULL_NODE) {
                if (node->parent_id == ancestor_id)
                    return true;
                node = getNodeById(node->parent_id);
            }
            return false;
        };

        const auto is_cycle_candidate = [this](const std::unique_ptr<SceneNode>& n) {
            return n->type == NodeType::SPLAT && n->model &&
                   (n->parent_id == NULL_NODE || isNodeEffectivelyVisible(n->parent_id));
        };

        auto visible = std::find_if(nodes_.begin(), nodes_.end(),
                                    [this](const std::unique_ptr<SceneNode>& n) {
                                        return n->type == NodeType::SPLAT && n->model &&
                                               isNodeEffectivelyVisible(n->id);
                                    });

        if (visible != nodes_.end()) {
            auto next = visible;
            do {
                next = nodes_.begin() + ((std::distance(nodes_.begin(), next) + 1) % nodes_.size());
                if (next == visible)
                    return EMPTY_PAIR;
            } while (!is_cycle_candidate(*next) || has_ancestor((*next)->id, (*visible)->id));

            (*visible)->visible = false;
            hidden_name = (*visible)->name;

            (*next)->visible = true;
            shown_name = (*next)->name;
        } else {
            auto first_splat = std::find_if(nodes_.begin(), nodes_.end(),
                                            is_cycle_candidate);
            if (first_splat == nodes_.end())
                return EMPTY_PAIR;
            (*first_splat)->visible = true;
            shown_name = (*first_splat)->name;
        }

        return {hidden_name, shown_name};
    }

    const lfs::core::SplatData* Scene::getCombinedModel() const {
        pollCombinedModelBuild();
        if (combined_model_build_failure_ &&
            combined_model_build_failure_->first == render_generation_.load(std::memory_order_acquire)) {
            return nullptr; // Never pair stale geometry with current transform/mask metadata.
        }
        if (!model_cache_valid_.load(std::memory_order_acquire)) {
            if (liveModelMutex() != nullptr && !training_model_node_.empty()) {
                rebuildModelCacheIfNeeded();
                return single_node_model_ ? single_node_model_ : cached_combined_.get();
            }
            requestCombinedModelBuildIfNeeded();
            size_t visible_count = 0;
            size_t visible_node_count = 0;
            for (const auto& node : nodes_) {
                const auto* model = effectiveModel(*node);
                if (node->type == NodeType::SPLAT && model && isNodeEffectivelyVisible(node->id)) {
                    visible_count += static_cast<size_t>(model->size());
                    ++visible_node_count;
                }
            }
            if (visible_node_count > 1 && (visible_count > 1'000'000 ||
                                           combinedModelBuildPending())) {
                // Keep the previous geometry while the worker builds its replacement.
                // retainedModelSlotIds() keeps transforms and visibility aligned with
                // that cache, including a single-node alias. The initial load still
                // returns null because no prepared model exists yet.
                return single_node_model_ ? single_node_model_ : cached_combined_.get();
            }
        }
        rebuildModelCacheIfNeeded();
        return single_node_model_ ? single_node_model_ : cached_combined_.get();
    }

    const lfs::core::SplatData* Scene::getCurrentCombinedModel() const {
        waitForCombinedModelBuild();
        if (combined_model_build_failure_ &&
            combined_model_build_failure_->first == render_generation_.load(std::memory_order_acquire)) {
            return nullptr;
        }
        rebuildModelCacheIfNeeded();
        return single_node_model_ ? single_node_model_ : cached_combined_.get();
    }

    bool Scene::hasPreparedCombinedModel() const {
        return peekCombinedModel() != nullptr;
    }

    const lfs::core::SplatData* Scene::peekCombinedModel() const {
        return single_node_model_ ? single_node_model_ : cached_combined_.get();
    }

    std::shared_ptr<const lfs::core::SplatData> Scene::sharePreparedCombinedModel() const {
        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        return single_node_model_ ? nullptr : cached_combined_;
    }

    void Scene::discardUnconsolidatedModelCache() const {
        if (consolidated_ || combined_model_build_running_.load(std::memory_order_acquire)) {
            return;
        }
        // Poll only a finished worker, so mode changes never block on a large
        // allocation. Its result is released together with any older aggregate.
        pollCombinedModelBuild();
        if (!cached_combined_) {
            return;
        }
        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        cached_combined_.reset();
        cached_combined_includes_hidden_ = false;
        cached_transform_indices_.reset();
        cached_visible_selection_indices_.reset();
        invalidateVisibleSelectionMaskCache();
        model_cache_valid_.store(false, std::memory_order_release);
        transform_cache_valid_.store(false, std::memory_order_release);
    }

    std::shared_ptr<lfs::core::Tensor> Scene::peekTransformIndices() const {
        return cached_transform_indices_;
    }

    std::shared_ptr<lfs::core::Tensor>
    Scene::selectionMaskSliceForNode(const NodeId node_id) const {
        if (node_id == NULL_NODE) {
            return nullptr;
        }

        const auto mask = getSelectionMask(SelectionDomain::Splat);
        const size_t expected_size = currentSelectionCapacity(SelectionDomain::Splat);
        if (!mask || !mask->is_valid() || mask->ndim() != 1 ||
            mask->numel() != expected_size) {
            return nullptr;
        }

        size_t offset = 0;
        for (const auto& node : nodes_) {
            const size_t node_capacity =
                nodeSelectionCapacity(*node, SelectionDomain::Splat);
            if (node->id == node_id) {
                if (node_capacity == 0 || offset + node_capacity > expected_size) {
                    return nullptr;
                }
                return std::make_shared<lfs::core::Tensor>(
                    mask->slice(0, offset, offset + node_capacity));
            }
            offset += node_capacity;
        }
        return nullptr;
    }

    Scene::CombinedModelBuild Scene::captureCombinedModelBuild(
        const bool include_hidden_splats) const {
        CombinedModelBuild build;
        build.generation = render_generation_.load(std::memory_order_acquire);
        build.includes_hidden_splats = include_hidden_splats;

        size_t selection_offset = 0;
        for (const auto& node : nodes_) {
            if (node->type != NodeType::SPLAT) {
                continue;
            }
            const auto* model = effectiveModel(*node);
            const size_t node_size = model
                                         ? static_cast<size_t>(model->size())
                                         : node->gaussian_count.load(std::memory_order_acquire);
            if (node->evaluated_model) {
                build.inputs.push_back({node->evaluated_model,
                                        isNodeEffectivelyVisible(node->id),
                                        selection_offset});
            } else if (node->model) {
                build.inputs.push_back({borrowCombinedModel(node->model.get()),
                                        isNodeEffectivelyVisible(node->id),
                                        selection_offset,
                                        node->id});
            }
            selection_offset += node_size;
        }
        build.full_selection_count = selection_offset;
        {
            std::lock_guard<std::mutex> lock(combined_model_mutex_);
            build.allocator = combined_model_allocator_;
        }
        return build;
    }

    std::shared_ptr<const lfs::core::SplatData> Scene::borrowCombinedModel(
        const lfs::core::SplatData* model) const {
        assert(model);
        const auto registry = combined_model_lifetime_;
        registry->retain(model);
        try {
            return std::shared_ptr<const lfs::core::SplatData>(
                model,
                [registry](const lfs::core::SplatData* input) {
                    registry->release(input);
                });
        } catch (...) {
            registry->release(model);
            throw;
        }
    }

    std::unique_ptr<lfs::core::SplatData>
    Scene::retireCombinedModelIfInFlight(
        std::unique_ptr<lfs::core::SplatData> model) const {
        return combined_model_lifetime_->retire(std::move(model));
    }

    Scene::CombinedModelBuild Scene::buildCombinedModelCache(
        std::vector<CombinedModelBuildInput> inputs,
        const size_t full_selection_count,
        SplatTensorAllocator allocator,
        const uint64_t generation,
        const bool include_hidden_splats) {
        CombinedModelBuild result;
        result.full_selection_count = full_selection_count;
        allocator = serialize_combined_model_allocator(std::move(allocator));
        result.allocator = allocator;
        result.generation = generation;
        result.includes_hidden_splats = include_hidden_splats;

        // This is deliberately a tensor-only concatenation. The source models
        // are shared by the snapshot and remain owned by the caller's Scene;
        // making a staging Scene here would clone every input before making the
        // same concatenated tensors again.
        struct ModelStats {
            size_t total_gaussians = 0;
            int max_sh_degree = 0;
            int max_active_sh_degree = 0;
            float total_scene_scale = 0.0f;
        };

        std::vector<const CombinedModelBuildInput*> selected_inputs;
        selected_inputs.reserve(inputs.size());
        for (const auto& input : inputs) {
            if (input.model && (include_hidden_splats || input.visible)) {
                selected_inputs.push_back(&input);
            }
        }
        if (selected_inputs.empty()) {
            result.inputs = std::move(inputs);
            return result;
        }

        // A worker does not inherit the caller's thread-local backend scope.
        // Factory allocations follow the actual source storage instead.
        const GpuBackendScope backend_scope(
            gpu_backend_of(selected_inputs.front()->model->means_raw()).value_or(default_gpu_backend()));
        // LOD-tree models draw flat here, so they contribute their leaves: interior nodes are
        // hidden and opacity decoded, with rows kept for selection and transform indices.
        std::vector<std::shared_ptr<const SplatData>> models;
        models.reserve(selected_inputs.size());
        for (const auto* input : selected_inputs) {
            const auto& tree = input->model->lod_tree;
            models.push_back(tree && tree->has_tree() ? make_lod_leaf_view(*input->model) : input->model);
        }

        for (const auto* input : selected_inputs) {
            LFS_ASSERT_MSG(input->model->means_raw().device() == selected_inputs.front()->model->means_raw().device() &&
                               gpu_backend_of(input->model->means_raw()) == gpu_backend_of(selected_inputs.front()->model->means_raw()),
                           "Combined models must share one tensor backend");
        }
        std::vector<size_t> cached_sizes;
        cached_sizes.reserve(selected_inputs.size());
        ModelStats stats{};
        for (const auto& model_ptr : models) {
            const auto& model = *model_ptr;

            const size_t node_size = static_cast<size_t>(model.size());
            cached_sizes.push_back(node_size);
            stats.total_gaussians += node_size;
            const auto& shN_tensor = model.shN_raw();
            const auto model_layout_rest = model.max_sh_coeffs_rest();
            if (shN_tensor.is_valid() && shN_tensor.numel() > 0 && model_layout_rest > 0) {
                stats.max_sh_degree = std::max(stats.max_sh_degree, model.get_max_sh_degree());
            }
            stats.max_active_sh_degree = std::max(stats.max_active_sh_degree,
                                                  model.get_active_sh_degree());
            stats.total_scene_scale += model.get_scene_scale();
        }

        const Device device = models[0]->means_raw().device();
        constexpr int SH0_COEFFS = 1;
        const auto dst_layout_rest = sh_rest_coefficients_for_degree(stats.max_sh_degree);
        const size_t shN_swizzled_floats =
            sh_swizzled_float_count(stats.total_gaussians, dst_layout_rest);
        const size_t total = stats.total_gaussians;
        const auto alloc_param = [&allocator, device](TensorShape shape,
                                                      const size_t rows,
                                                      const std::string_view name) -> Tensor {
            return allocator ? allocator(std::move(shape), rows, DataType::Float32, name)
                             : Tensor::empty(std::move(shape), device);
        };

        Tensor means = alloc_param(TensorShape({total, 3}), total, "SplatData.means");
        Tensor sh0 = alloc_param(
            TensorShape({total, static_cast<size_t>(SH0_COEFFS), 3}),
            total,
            "SplatData.sh0");
        // Encode the aggregate in bounded bands. A full float aggregate plus
        // a canonical copy of each q16 source can exceed the models' own storage
        // several times over, even though the final renderer buffer would fit.
        // Keep the original path until both required workspaces fit within
        // its full float aggregate. Float-only inputs need no decode workspace.
        constexpr size_t band_size = 65536;
        uint32_t decode_rest = 0;
        for (const auto& model : models)
            if (model->shN_value_quantized())
                decode_rest = std::max(decode_rest, static_cast<uint32_t>(model->max_sh_coeffs_rest()));
        const size_t band_floats = sh_swizzled_float_count(std::min(total, band_size), dst_layout_rest);
        const size_t decode_floats = decode_rest ? sh_swizzled_float_count(std::min(total, band_size), decode_rest) : 0;
        const bool banded_q16 = band_floats + decode_floats < shN_swizzled_floats && allocator && sh_value_quant::enabled() && dst_layout_rest > 0 &&
                                std::all_of(models.begin(), models.end(), [](const auto& model_ptr) {
                                    const auto& model = *model_ptr;
                                    return !model.shN_raw().is_valid() || model.shN_raw().numel() == 0 ||
                                           model.shN_raw().dtype() == DataType::Float32 || model.shN_value_quantized();
                                });
        Tensor shN_bounds;
        Tensor shN;
        if (banded_q16) {
            const size_t cells = sh_value_quant::sh_value_u16_count(total, dst_layout_rest);
            const size_t bounds = sh_value_quant::n_bounds_for_prims(total) * 2;
            const size_t capacity = std::max(total, means.capacity());
            const size_t capacity_cells = sh_value_quant::sh_value_u16_count(capacity, dst_layout_rest);
            const size_t capacity_bounds = sh_value_quant::n_bounds_for_prims(capacity) * 2;
            shN = allocator(TensorShape({cells}), capacity_cells, DataType::Float16, "SplatData.shN");
            shN_bounds = allocator(TensorShape({bounds}), capacity_bounds, DataType::Float32, "SplatData.shN_value_bounds");
            auto band = Tensor::empty_exact({band_floats});
            auto decoded = decode_floats ? Tensor::empty_exact({decode_floats}) : Tensor{};
            for (size_t begin = 0; begin < total; begin += band_size) {
                const size_t count = std::min(band_size, total - begin);
                band.zero_();
                size_t source_begin = 0;
                for (const auto& model_ptr : models) {
                    const auto& model = *model_ptr;
                    const size_t source_end = source_begin + model.size();
                    const size_t overlap_begin = std::max(begin, source_begin);
                    const size_t overlap_end = std::min(begin + count, source_end);
                    const auto rest = static_cast<uint32_t>(model.max_sh_coeffs_rest());
                    if (overlap_begin < overlap_end && rest > 0 && model.shN_raw().is_valid() && model.shN_raw().numel() > 0) {
                        const size_t n = overlap_end - overlap_begin;
                        if (model.shN_value_quantized()) {
                            sh_codec(model.shN_raw(), decoded,
                                     {.source_format = ShFormat::Q16, .source_rows = model.size(), .destination_rows = n, .count = n, .source_rest = rest, .destination_rest = rest, .source_offset = overlap_begin - source_begin, .match_cpu_rounding = true},
                                     nullptr, &model.shN_value_bounds());
                            sh_codec(decoded, band,
                                     {.source_rows = n, .destination_rows = count, .count = n, .source_rest = rest, .destination_rest = dst_layout_rest, .destination_offset = overlap_begin - begin});
                        } else {
                            sh_codec(model.shN_raw(), band,
                                     {.source_rows = model.size(), .destination_rows = count, .count = n, .source_rest = rest, .destination_rest = dst_layout_rest, .source_offset = overlap_begin - source_begin, .destination_offset = overlap_begin - begin});
                        }
                    }
                    source_begin = source_end;
                }
                const auto cell_begin = sh_value_quant::sh_value_u16_count(begin, dst_layout_rest);
                const auto bounds_begin = sh_value_quant::n_bounds_for_prims(begin) * 2;
                auto output = shN.slice(0, cell_begin, cell_begin + sh_value_quant::sh_value_u16_count(count, dst_layout_rest));
                auto output_bounds = shN_bounds.slice(0, bounds_begin, bounds_begin + sh_value_quant::n_bounds_for_prims(count) * 2);
                sh_codec(band, output,
                         {.destination_format = ShFormat::Q16, .source_rows = count, .destination_rows = count, .count = count, .source_rest = dst_layout_rest, .destination_rest = dst_layout_rest},
                         nullptr, nullptr, &output_bounds);
            }
        } else if (shN_swizzled_floats > 0) {
            const bool q16_float_workspace =
                static_cast<bool>(allocator) && sh_value_quant::enabled();
            if (allocator && !q16_float_workspace) {
                shN = allocator(TensorShape({shN_swizzled_floats}),
                                shN_swizzled_floats,
                                DataType::Float32,
                                "SplatData.shN");
                shN.zero_();
            } else {
                shN = Tensor::zeros_direct(TensorShape({shN_swizzled_floats}),
                                           shN_swizzled_floats,
                                           Device::GPU);
            }
        } else {
            shN = Tensor::zeros({0}, Device::GPU);
        }
        Tensor opacity = alloc_param(TensorShape({total, 1}), total, "SplatData.opacity");
        Tensor scaling = alloc_param(TensorShape({total, 3}), total, "SplatData.scaling");
        Tensor rotation = alloc_param(TensorShape({total, 4}), total, "SplatData.rotation");

        const bool has_any_deleted = std::any_of(
            models.begin(), models.end(),
            [](const auto& model) { return model->has_deleted_mask(); });
        const bool has_any_linear_opacity = std::any_of(
            models.begin(), models.end(),
            [](const auto& model) { return model->has_linear_opacity(); });
        Tensor deleted = has_any_deleted
                             ? Tensor::zeros({total}, device, DataType::Bool)
                             : Tensor();
        Tensor opacity_linear = has_any_linear_opacity
                                    ? Tensor::empty({total, 1}, device, DataType::Float32)
                                    : Tensor();
        std::vector<int> transform_indices_data(total);

        size_t offset = 0;
        for (size_t i = 0; i < models.size(); ++i) {
            const auto& model = *models[i];
            const size_t size = cached_sizes[i];
            if (size == 0)
                continue;
            std::fill(transform_indices_data.begin() + offset,
                      transform_indices_data.begin() + offset + size,
                      static_cast<int>(i));

            means.slice(0, offset, offset + size).copy_from(model.means_raw());
            scaling.slice(0, offset, offset + size).copy_from(model.scaling_raw());
            rotation.slice(0, offset, offset + size).copy_from(model.rotation_raw());
            sh0.slice(0, offset, offset + size).copy_from(model.sh0_raw());
            opacity.slice(0, offset, offset + size).copy_from(model.opacity_raw());
            if (has_any_linear_opacity) {
                Tensor model_linear =
                    model.has_linear_opacity()
                        ? model.opacity_linear_raw().reshape({static_cast<int>(size), 1})
                        : model.opacity_raw().sigmoid().reshape({static_cast<int>(size), 1});
                if (const auto dst_backend = gpu_backend_of(opacity_linear);
                    dst_backend && gpu_backend_of(model_linear) != dst_backend) {
                    model_linear = model_linear.to(*dst_backend);
                } else if (model_linear.device() != device) {
                    model_linear = model_linear.to(device);
                }
                opacity_linear.slice(0, offset, offset + size).copy_from(model_linear);
            }

            if (!banded_q16 && stats.max_sh_degree > 0 && model.shN_raw().is_valid() &&
                model.shN_raw().numel() > 0) {
                const auto model_layout_rest =
                    static_cast<std::uint32_t>(model.max_sh_coeffs_rest());
                if (model_layout_rest > 0) {
                    copy_sh_coefficients(model, shN, offset, dst_layout_rest);
                }
            }

            if (has_any_deleted && model.has_deleted_mask()) {
                deleted.slice(0, offset, offset + size).copy_from(model.deleted());
            }
            offset += size;
        }

        result.transform_indices = std::make_shared<Tensor>(
            Tensor::from_vector(transform_indices_data, {total}, Device::CPU).gpu());
        if (total != full_selection_count) {
            std::vector<int> visible_indices(total);
            size_t visible_offset = 0;
            for (const auto* input : selected_inputs) {
                const size_t size = static_cast<size_t>(input->model->size());
                for (size_t j = 0; j < size; ++j) {
                    visible_indices[visible_offset + j] =
                        static_cast<int>(input->selection_offset + j);
                }
                visible_offset += size;
            }
            result.visible_selection_indices = std::make_shared<Tensor>(
                Tensor::from_vector(visible_indices, {total}, Device::CPU).gpu());
        }

        result.model = std::make_shared<SplatData>(
            stats.max_sh_degree,
            std::move(means),
            std::move(sh0),
            std::move(shN),
            std::move(scaling),
            std::move(rotation),
            std::move(opacity),
            stats.total_scene_scale / selected_inputs.size(),
            SplatData::ShNLayout::Swizzled);
        if (banded_q16) {
            result.model->set_active_sh_degree(stats.max_active_sh_degree, std::move(shN_bounds));
            result.model->set_tensor_allocator(allocator);
            result.needs_memory_pool_trim = true;
        } else {
            result.model->set_active_sh_degree(stats.max_active_sh_degree);
            result.needs_memory_pool_trim = commit_combined_model_q16(*result.model, allocator);
        }
        bool combined_antialiased = false;
        bool saw_visible_input = false;
        for (const auto& model_ptr : models) {
            const size_t total_rows = static_cast<size_t>(model_ptr->size());
            const size_t deleted_rows = model_ptr->has_deleted_mask()
                                            ? std::min(model_ptr->deleted_count(), total_rows)
                                            : 0;
            if (total_rows > deleted_rows) {
                combined_antialiased = saw_visible_input
                                           ? (combined_antialiased && model_ptr->is_antialiased())
                                           : model_ptr->is_antialiased();
                saw_visible_input = true;
            }
        }
        result.model->set_antialiased(combined_antialiased);
        if (has_any_linear_opacity) {
            result.model->set_opacity_linear(std::move(opacity_linear));
        }
        if (has_any_deleted) {
            result.model->deleted() = std::move(deleted);
            result.model->refresh_deleted_count();
        }
        result.inputs = std::move(inputs);
        return result;
    }

    bool Scene::installCombinedModelCache(CombinedModelBuild build) const {
        if (build.completion)
            build.completion->wait();
        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        if (!build.model ||
            build.generation != render_generation_.load(std::memory_order_acquire)) {
            return false;
        }
        cached_combined_ = std::move(build.model);
        cached_combined_includes_hidden_ = build.includes_hidden_splats;
        cached_combined_node_ids_.clear();
        bool missing_node_id = false;
        for (const auto& input : build.inputs) {
            if (input.model && (build.includes_hidden_splats || input.visible)) {
                if (input.node_id == NULL_NODE) {
                    missing_node_id = true;
                    break;
                }
                cached_combined_node_ids_.push_back(input.node_id);
            }
        }
        if (missing_node_id) {
            cached_combined_node_ids_.clear();
        }
        cached_transform_indices_ = std::move(build.transform_indices);
        cached_visible_selection_indices_ = std::move(build.visible_selection_indices);
        single_node_model_ = nullptr;
        single_node_id_ = NULL_NODE;
        model_cache_valid_.store(true, std::memory_order_release);
        transform_cache_valid_.store(false, std::memory_order_release);
        invalidateVisibleSelectionMaskCache();
        if (build.needs_memory_pool_trim) {
            Tensor::trim_memory_pool();
        }
        return true;
    }

    void Scene::pollCombinedModelBuild() const {
        if (!combined_model_lifetime_) {
            return;
        }
        if (!combined_model_build_thread_) {
            combined_model_lifetime_->releaseRetiredAfterJoin();
            return;
        }
        if (combined_model_build_running_.load(std::memory_order_acquire)) {
            return;
        }

        std::optional<CombinedModelBuild> completed;
        {
            std::lock_guard<std::mutex> lock(combined_model_build_mutex_);
            if (completed_combined_model_build_ && completed_combined_model_build_->completion) {
                try {
                    if (!completed_combined_model_build_->completion->ready())
                        return;
                } catch (const std::exception& error) {
                    LOG_ERROR("Combined model completion query failed: {}", error.what());
                }
            }
            completed = std::move(completed_combined_model_build_);
            completed_combined_model_build_.reset();
        }
        if (combined_model_build_thread_->joinable()) {
            combined_model_build_thread_->join();
        }
        combined_model_build_thread_.reset();
        {
            if (completed) {
                if (import_validation_.load() && !completed->error.empty()) {
                    combined_model_build_failure_ = std::pair{completed->generation, completed->error};
                    if (completed->generation == render_generation_.load(std::memory_order_acquire))
                        events::state::CombinedModelBuildFailed{
                            .error = completed->error,
                            .generation = completed->generation}
                            .emit();
                }
                try {
                    if (!completed->model) {
                        LOG_ERROR("Combined model worker result dropped: no model was produced");
                    } else if (!installCombinedModelCache(std::move(*completed))) {
                        LOG_DEBUG("Combined model worker result dropped: cache generation is stale");
                    }
                } catch (const std::exception& error) {
                    LOG_ERROR("Combined model worker result dropped: completion failed: {}", error.what());
                }
            }
        }
        // Release completion and input aliases before retiring source models.
        completed.reset();
        combined_model_lifetime_->releaseRetiredAfterJoin();
    }

    void Scene::waitForCombinedModelBuild() const {
        if (combined_model_build_thread_ && combined_model_build_thread_->joinable()) {
            combined_model_build_thread_->join();
        }
        {
            std::lock_guard<std::mutex> lock(combined_model_build_mutex_);
            if (completed_combined_model_build_ && completed_combined_model_build_->completion) {
                try {
                    completed_combined_model_build_->completion->wait();
                } catch (const std::exception& error) {
                    LOG_ERROR("Combined model completion failed: {}", error.what());
                    completed_combined_model_build_.reset();
                }
            }
        }
        pollCombinedModelBuild();
    }

    void Scene::requestCombinedModelBuild(bool include_hidden_splats) const {
        pollCombinedModelBuild();
        // An explicit request retries a failed generation; automatic frame polls do not.
        combined_model_build_failure_.reset();
        requestCombinedModelBuildIfNeeded(include_hidden_splats);
    }

    bool Scene::combinedModelBuildPending() const {
        if (combined_model_build_running_.load(std::memory_order_acquire)) {
            return true;
        }
        std::lock_guard<std::mutex> lock(combined_model_build_mutex_);
        return completed_combined_model_build_.has_value();
    }

    std::string Scene::combinedModelBuildError() const {
        pollCombinedModelBuild();
        if (combined_model_build_failure_ &&
            combined_model_build_failure_->first == render_generation_.load(std::memory_order_acquire))
            return combined_model_build_failure_->second;
        return {};
    }

    void Scene::requestCombinedModelBuildIfNeeded(const bool include_hidden_splats) const {
        if (!include_hidden_splats && liveModelMutex() != nullptr && !training_model_node_.empty()) {
            return;
        }
        if (combined_model_build_failure_ &&
            combined_model_build_failure_->first == render_generation_.load(std::memory_order_acquire))
            return;
        if (combinedModelBuildPending()) {
            return;
        }

        auto snapshot = captureCombinedModelBuild(include_hidden_splats);
        const size_t selected_nodes = std::count_if(
            snapshot.inputs.begin(), snapshot.inputs.end(),
            [include_hidden_splats](const CombinedModelBuildInput& input) {
                return include_hidden_splats || input.visible;
            });
        size_t selected_gaussians = 0;
        for (const auto& input : snapshot.inputs) {
            if ((include_hidden_splats || input.visible) && input.model) {
                selected_gaussians += static_cast<size_t>(input.model->size());
            }
        }
        if (selected_nodes < 2) {
            return;
        }
        if (!include_hidden_splats && selected_gaussians <= 1'000'000) {
            return;
        }

        {
            std::lock_guard<std::mutex> lock(combined_model_build_mutex_);
            completed_combined_model_build_.reset();
        }
        combined_model_build_running_.store(true, std::memory_order_release);
        combined_model_build_thread_.emplace(
            [this, include_hidden_splats, snapshot = std::move(snapshot)]() mutable {
                CombinedModelBuild built;
                const auto generation = snapshot.generation;
                try {
                    built = buildCombinedModelCache(
                        snapshot.inputs,
                        snapshot.full_selection_count,
                        snapshot.allocator,
                        snapshot.generation,
                        include_hidden_splats);
                    order_combined_build_outputs(built);
                } catch (const std::exception& error) {
                    settle_failed_combined_build(snapshot.inputs);
                    LOG_ERROR("Combined model worker failed: {}", error.what());
                    built = {};
                    built.generation = generation;
                    built.error = error.what();
                } catch (...) {
                    settle_failed_combined_build(snapshot.inputs);
                    LOG_ERROR("Combined model worker failed with an unknown exception");
                    built = {};
                    built.generation = generation;
                    built.error = "Could not prepare the imported models for rendering";
                }
                {
                    std::lock_guard<std::mutex> lock(combined_model_build_mutex_);
                    completed_combined_model_build_ = std::move(built);
                }
                combined_model_build_running_.store(false, std::memory_order_release);
                // Visibility edits also need a redraw when their aggregate
                // is ready; otherwise an idle viewport retains the old frame.
                events::state::CombinedModelBuildReady{.scene = this}.emit();
            });
    }

    size_t Scene::consolidateNodeModels() {
        if (hasExternalPreview())
            return 0;
        pollCombinedModelBuild();
        if (preserve_source_models_)
            return 0;
        // Consolidation releases the per-node models with their motion rows and any evaluated copies.
        if (std::ranges::any_of(nodes_, [](const auto& node) {
                return node->evaluated_model || node->evaluated_point_cloud || node->evaluated_mesh ||
                       (node->model && node->model->has_temporal_motion());
            }))
            return 0;
        const size_t loaded_splat_count = std::count_if(
            nodes_.begin(), nodes_.end(),
            [](const std::unique_ptr<SceneNode>& node) {
                return node->type == NodeType::SPLAT && node->model && !node->evaluated_model;
            });
        if (loaded_splat_count < 2) {
            return 0;
        }

        if (!(cached_combined_includes_hidden_ && cached_combined_ &&
              model_cache_valid_.load(std::memory_order_acquire))) {
            model_cache_valid_.store(false, std::memory_order_release);
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
            single_node_model_ = nullptr;
            cached_transform_indices_.reset();
            cached_visible_selection_indices_.reset();
            invalidateVisibleSelectionMaskCache();
            rebuildModelCacheIfNeeded(/*include_hidden_splats=*/true);
        }

        if (single_node_model_ || !cached_combined_) {
            return 0;
        }

        consolidated_node_slots_.clear();
        size_t consolidated = 0;
        size_t consolidated_gaussians = 0;
        for (auto& node : nodes_) {
            if (node->type == NodeType::SPLAT && node->model && !node->evaluated_model) {
                const size_t gaussian_count = static_cast<size_t>(node->model->size());
                consolidated_node_slots_.push_back({.id = node->id,
                                                    .gaussian_count = gaussian_count,
                                                    .active_sh_degree = node->model->get_active_sh_degree(),
                                                    .antialiased = node->model->is_antialiased()});
                consolidated_gaussians += gaussian_count;
                (void)retireCombinedModelIfInFlight(std::move(node->model));
                ++consolidated;
            }
        }

        if (consolidated > 0) {
            consolidated_ = true;
            constexpr size_t BYTES_PER_GAUSSIAN = 3 * 4 + 1 * 3 * 4 + 3 * 4 + 4 * 4 + 1 * 4;
            const size_t saved_mb = consolidated_gaussians * BYTES_PER_GAUSSIAN / (1024 * 1024);
            LOG_INFO("Consolidated {} nodes, saved ~{} MB VRAM", consolidated, saved_mb);
            ++consolidated_generation_;
            notifyMutation(MutationType::VISIBILITY_CHANGED);
        }

        return consolidated;
    }

    std::unique_ptr<lfs::core::SplatData>
    Scene::extractConsolidatedNodeModel(const Uuid& uuid) const {
        if (!consolidated_) {
            return nullptr;
        }

        const SceneNode* node = getNodeByUuid(uuid);
        if (!node || node->type != NodeType::SPLAT) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        if (!cached_combined_ || consolidated_node_slots_.empty()) {
            return nullptr;
        }

        const auto& combined = *cached_combined_;
        const size_t combined_n = static_cast<size_t>(combined.size());
        assert(combined.means_raw().is_valid());
        assert(combined.means_raw().ndim() >= 1);
        assert(static_cast<size_t>(combined.means_raw().size(0)) == combined_n);

        size_t start = 0;
        bool found = false;
        size_t count = 0;
        int active_sh_degree = combined.get_active_sh_degree();
        bool slot_antialiased = combined.is_antialiased();
        for (const auto& slot : consolidated_node_slots_) {
            if (slot.id == node->id) {
                found = true;
                count = slot.gaussian_count;
                if (slot.active_sh_degree >= 0)
                    active_sh_degree = slot.active_sh_degree;
                slot_antialiased = slot.antialiased;
                break;
            }
            start += slot.gaussian_count;
        }
        if (!found) {
            return nullptr;
        }

        assert(start <= combined_n);
        assert(count <= combined_n - start);

        const auto device = combined.means_raw().device();
        Tensor keep = Tensor::zeros_bool({combined_n}, device);
        if (count > 0) {
            keep.slice(0, start, start + count).copy_from(Tensor::ones_bool({count}, device));
        }
        if (combined.has_deleted_mask() &&
            combined.deleted().numel() == combined_n) {
            keep = keep.logical_and(
                combined.deleted().logical_not().to(keep.device()));
        }

        auto extracted = extract_by_mask(combined, keep);
        extracted.set_active_sh_degree(std::clamp(active_sh_degree, 0, extracted.get_max_sh_degree()));
        extracted.set_antialiased(slot_antialiased);
        const size_t kept = static_cast<size_t>(keep.count_nonzero());
        assert(static_cast<size_t>(extracted.size()) == kept);
        assert(kept <= count);
        if (kept == 0) {
            return std::make_unique<lfs::core::SplatData>(std::move(extracted));
        }

        assert(extracted.means_raw().is_valid());
        assert(extracted.means_raw().ndim() >= 1);
        assert(static_cast<size_t>(extracted.means_raw().size(0)) == kept);
        assert(extracted.get_max_sh_degree() == combined.get_max_sh_degree());
        return std::make_unique<lfs::core::SplatData>(std::move(extracted));
    }

    void Scene::removeConsolidatedNodeData(const NodeId id) {
        if (!consolidated_ || consolidated_node_slots_.empty()) {
            return;
        }

        std::lock_guard<std::mutex> lock(combined_model_mutex_);

        const auto slot_it = std::find_if(consolidated_node_slots_.begin(), consolidated_node_slots_.end(),
                                          [id](const ConsolidatedNodeSlot& slot) { return slot.id == id; });
        if (slot_it == consolidated_node_slots_.end()) {
            return;
        }

        slot_it->id = NULL_NODE;
        ++consolidated_generation_;
        cached_transform_indices_.reset();
        cached_visible_selection_indices_.reset();
        invalidateVisibleSelectionMaskCache();
        model_cache_valid_.store(false, std::memory_order_release);
        transform_cache_valid_.store(false, std::memory_order_release);
    }

    std::optional<Scene::ConsolidatedCompactionSnapshot> Scene::captureConsolidatedCompaction() const {
        if (!consolidated_) {
            return std::nullopt;
        }

        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        if (!cached_combined_ || consolidated_node_slots_.empty()) {
            return std::nullopt;
        }

        bool has_removed_slot = false;
        auto slots = consolidated_node_slots_;
        for (auto& slot : slots) {
            if (slot.id == NULL_NODE || !getNodeById(slot.id)) {
                slot.id = NULL_NODE;
                has_removed_slot = true;
            }
        }

        if (!has_removed_slot) {
            return std::nullopt;
        }

        Tensor deleted_mask_snapshot;
        if (cached_combined_->has_deleted_mask() &&
            cached_combined_->deleted().numel() == static_cast<size_t>(cached_combined_->size())) {
            deleted_mask_snapshot = cached_combined_->deleted().clone();
        }

        return ConsolidatedCompactionSnapshot{
            .model = cached_combined_,
            .slots = std::move(slots),
            .generation = consolidated_generation_,
            .deleted_mask_version = cached_combined_->deleted_mask_version(),
            .deleted_mask = std::move(deleted_mask_snapshot),
            .allocator = combined_model_allocator_,
        };
    }

    namespace {
        [[nodiscard]] bool compute_slot_antialiased(
            const std::vector<Scene::ConsolidatedNodeSlot>& slots,
            const std::vector<bool>& deleted_host,
            const size_t total_rows,
            const bool skip_null_slots) {
            bool result = false;
            bool saw_visible = false;
            size_t offset = 0;
            for (const auto& slot : slots) {
                if (offset >= total_rows) {
                    break;
                }
                const size_t count = std::min(slot.gaussian_count, total_rows - offset);
                if ((!skip_null_slots || slot.id != NULL_NODE) && count > 0) {
                    bool has_visible = true;
                    if (!deleted_host.empty()) {
                        has_visible = false;
                        const size_t end = std::min(offset + count, deleted_host.size());
                        for (size_t row = offset; row < end; ++row) {
                            if (!deleted_host[row]) {
                                has_visible = true;
                                break;
                            }
                        }
                    }
                    if (has_visible) {
                        result = saw_visible ? (result && slot.antialiased) : slot.antialiased;
                        saw_visible = true;
                    }
                }
                offset += slot.gaussian_count;
            }
            return result;
        }
    } // namespace

    std::shared_ptr<lfs::core::SplatData> Scene::compactConsolidatedSnapshot(
        const ConsolidatedCompactionSnapshot& snapshot,
        std::vector<ConsolidatedNodeSlot>& compacted_slots) {
        compacted_slots.clear();

        const auto& source = snapshot.model;
        if (!source || source->size() == 0 || snapshot.slots.empty()) {
            return nullptr;
        }

        struct LiveRange {
            size_t src_start = 0;
            size_t count = 0;
            size_t dst_start = 0;
        };

        const size_t old_size = static_cast<size_t>(source->size());
        std::vector<LiveRange> live_ranges;
        live_ranges.reserve(snapshot.slots.size());

        size_t src_offset = 0;
        size_t dst_offset = 0;
        for (const auto& slot : snapshot.slots) {
            if (src_offset >= old_size) {
                break;
            }

            const size_t count = std::min(slot.gaussian_count, old_size - src_offset);
            if (slot.id != NULL_NODE && count > 0) {
                live_ranges.push_back({.src_start = src_offset,
                                       .count = count,
                                       .dst_start = dst_offset});
                compacted_slots.push_back({.id = slot.id,
                                           .gaussian_count = count,
                                           .active_sh_degree = slot.active_sh_degree,
                                           .antialiased = slot.antialiased});
                dst_offset += count;
            }
            src_offset += slot.gaussian_count;
        }

        const size_t new_size = dst_offset;
        if (new_size == 0) {
            return nullptr;
        }

        const GpuBackendScope backend_scope(gpu_backend_of(source->means_raw()).value_or(default_gpu_backend()));
        const auto device = source->means_raw().device();
        const auto& alloc = snapshot.allocator;
        const auto alloc_param = [&](TensorShape shape, const size_t rows, const std::string_view name) -> Tensor {
            return alloc ? alloc(std::move(shape), rows, DataType::Float32, name)
                         : Tensor::empty(std::move(shape), device);
        };
        const auto copy_live_ranges = [&](const Tensor& src, const std::string_view name) {
            auto dims = src.shape().dims();
            dims[0] = new_size;
            Tensor dst = alloc_param(TensorShape(dims), new_size, name);
            for (const auto& range : live_ranges) {
                dst.slice(0, range.dst_start, range.dst_start + range.count).copy_from(src.slice(0, range.src_start, range.src_start + range.count));
            }
            return dst;
        };

        Tensor deleted;
        if (snapshot.deleted_mask.is_valid() && snapshot.deleted_mask.numel() == old_size) {
            deleted = Tensor::empty({new_size}, device, DataType::Bool);
            for (const auto& range : live_ranges) {
                deleted.slice(0, range.dst_start, range.dst_start + range.count)
                    .copy_from(snapshot.deleted_mask.slice(0, range.src_start, range.src_start + range.count));
            }
        }

        Tensor shN;
        lfs::core::SplatData::ShNLayout shN_layout = lfs::core::SplatData::ShNLayout::Swizzled;
        const auto layout_rest = static_cast<std::uint32_t>(source->max_sh_coeffs_rest());
        if (layout_rest > 0 && source->shN_raw().is_valid() && source->shN_raw().numel() > 0) {
            const size_t shN_floats = lfs::core::sh_swizzled_float_count(new_size, layout_rest);
            const bool q16_float_workspace =
                static_cast<bool>(alloc) && sh_value_quant::enabled();
            if (alloc && !q16_float_workspace) {
                shN = alloc(TensorShape({shN_floats}), shN_floats, DataType::Float32, "SplatData.shN");
                shN.zero_();
            } else {
                shN = Tensor::zeros_direct(TensorShape({shN_floats}), shN_floats, Device::GPU);
            }
            for (const auto& range : live_ranges) {
                sh_codec(source->shN_raw(), shN,
                         {.source_format = sh_storage_format(source->shN_raw(), source->shN_value_bounds()),
                          .source_rows = old_size,
                          .destination_rows = new_size,
                          .count = range.count,
                          .source_rest = layout_rest,
                          .destination_rest = layout_rest,
                          .source_offset = range.src_start,
                          .destination_offset = range.dst_start},
                         nullptr, source->shN_value_quantized() ? &source->shN_value_bounds() : nullptr);
            }
        } else {
            shN = Tensor::zeros({0}, Device::GPU);
        }

        auto compacted = std::make_shared<lfs::core::SplatData>(
            source->get_max_sh_degree(),
            copy_live_ranges(source->means_raw(), "SplatData.means"),
            copy_live_ranges(source->sh0_raw(), "SplatData.sh0"),
            std::move(shN),
            copy_live_ranges(source->scaling_raw(), "SplatData.scaling"),
            copy_live_ranges(source->rotation_raw(), "SplatData.rotation"),
            copy_live_ranges(std::as_const(*source).opacity_raw(), "SplatData.opacity"),
            source->get_scene_scale(),
            shN_layout);
        compacted->set_active_sh_degree(source->get_active_sh_degree());
        if (source->has_linear_opacity()) {
            const auto& lin_src = source->opacity_linear_raw();
            auto dims = lin_src.shape().dims();
            dims[0] = new_size;
            Tensor compacted_linear = Tensor::empty(TensorShape(dims), lin_src.device(), lin_src.dtype());
            for (const auto& range : live_ranges) {
                compacted_linear.slice(0, range.dst_start, range.dst_start + range.count)
                    .copy_from(lin_src.slice(0, range.src_start, range.src_start + range.count));
            }
            compacted->set_opacity_linear(std::move(compacted_linear));
        }
        const auto deleted_host = deleted.is_valid()
                                      ? deleted.cpu().to_vector_bool()
                                      : std::vector<bool>{};
        compacted->set_antialiased(
            compute_slot_antialiased(compacted_slots, deleted_host, new_size, false));
        if (commit_combined_model_q16(*compacted, snapshot.allocator)) {
            Tensor::trim_memory_pool();
        }

        if (deleted.is_valid()) {
            compacted->deleted() = std::move(deleted);
            compacted->refresh_deleted_count();
        }

        const auto& frozen_ranges = source->frozen_ranges();
        if (!frozen_ranges.empty()) {
            const auto add_range = [](std::vector<SplatData::FrozenRange>& ranges, const size_t start, const size_t end) {
                if (end <= start) {
                    return;
                }
                if (!ranges.empty() && ranges.back().start + ranges.back().count == start) {
                    ranges.back().count += end - start;
                } else {
                    ranges.push_back({.start = start, .count = end - start});
                }
            };
            std::vector<SplatData::FrozenRange> remapped_ranges;
            for (const auto& range : frozen_ranges) {
                if (range.count == 0 || range.start >= old_size) {
                    continue;
                }
                const size_t old_range_end = std::min(old_size, range.start + range.count);
                for (const auto& live : live_ranges) {
                    const size_t live_end = live.src_start + live.count;
                    const size_t overlap_start = std::max(range.start, live.src_start);
                    const size_t overlap_end = std::min(old_range_end, live_end);
                    if (overlap_end <= overlap_start) {
                        continue;
                    }
                    const size_t remapped_start = live.dst_start + (overlap_start - live.src_start);
                    add_range(remapped_ranges, remapped_start, remapped_start + (overlap_end - overlap_start));
                }
            }
            compacted->set_frozen_ranges(std::move(remapped_ranges));
        }

        TensorCompletion completion;
        completion.include(source->means_raw());
        completion.wait();

        LOG_INFO("Consolidated compaction removed {} gaussians ({} -> {})",
                 old_size - new_size,
                 old_size,
                 new_size);
        return compacted;
    }

    bool Scene::installConsolidatedCompaction(const std::shared_ptr<lfs::core::SplatData>& model,
                                              std::vector<ConsolidatedNodeSlot> slots,
                                              const uint64_t generation,
                                              const std::optional<uint64_t> expected_deleted_mask_version) {
        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        if (!consolidated_ || generation != consolidated_generation_ ||
            (expected_deleted_mask_version.has_value() && cached_combined_ &&
             cached_combined_->deleted_mask_version() != *expected_deleted_mask_version)) {
            return false;
        }

        if (!model || slots.empty()) {
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
            consolidated_node_slots_.clear();
            consolidated_ = false;
        } else {
            cached_combined_ = model;
            cached_combined_includes_hidden_ = true;
            consolidated_node_slots_ = std::move(slots);
            consolidated_ = true;
        }
        ++consolidated_generation_;

        cached_transform_indices_.reset();
        cached_visible_selection_indices_.reset();
        invalidateVisibleSelectionMaskCache();
        model_cache_valid_.store(false, std::memory_order_release);
        transform_cache_valid_.store(false, std::memory_order_release);
        return true;
    }

    void Scene::rebuildConsolidatedTransformIndices() const {
        if (!consolidated_ || !cached_combined_ || consolidated_node_slots_.empty()) {
            cached_transform_indices_.reset();
            return;
        }

        std::vector<int> transform_indices;
        for (size_t slot = 0; slot < consolidated_node_slots_.size(); ++slot) {
            const size_t count = consolidated_node_slots_[slot].gaussian_count;
            transform_indices.insert(transform_indices.end(), count, static_cast<int>(slot));
        }

        const size_t combined_size = static_cast<size_t>(cached_combined_->size());
        if (transform_indices.size() != combined_size) {
            LOG_WARN("Consolidated transform-index rebuild skipped: {} indices for {} gaussians",
                     transform_indices.size(),
                     combined_size);
            cached_transform_indices_.reset();
            return;
        }

        cached_transform_indices_ = std::make_shared<Tensor>(
            Tensor::from_vector(
                transform_indices,
                TensorShape({transform_indices.size()}),
                Device::CPU)
                .gpu());
    }

    std::vector<bool> Scene::getNodeVisibilityMask() const {
        if (const auto slot_ids = retainedModelSlotIds(); !slot_ids.empty()) {
            std::vector<bool> mask;
            mask.reserve(slot_ids.size());
            for (const NodeId id : slot_ids) {
                mask.push_back(getNodeById(id) && isNodeEffectivelyVisible(id));
            }
            return mask;
        }
        if (!consolidated_ || consolidated_node_slots_.empty()) {
            return {};
        }

        std::vector<bool> mask;
        mask.reserve(consolidated_node_slots_.size());
        for (const auto& slot : consolidated_node_slots_) {
            if (slot.id != NULL_NODE) {
                const auto* node = getNodeById(slot.id);
                if (!node) {
                    mask.push_back(false);
                    continue;
                }
                mask.push_back(isNodeEffectivelyVisible(node->id));
            } else {
                mask.push_back(false);
            }
        }
        return mask;
    }

    std::vector<Scene::VisibleMesh> Scene::getVisibleMeshes(bool include_collision) const {
        std::vector<VisibleMesh> result;
        for (const auto& node : nodes_) {
            const auto* mesh = node->type == NodeType::MESH ? effectiveMesh(*node) : nullptr;
            if ((mesh || (include_collision && node->collision)) && isNodeEffectivelyVisible(node->id)) {
                result.push_back({mesh, getWorldTransform(node->id), node->id, false, node->collision});
            }
        }
        return result;
    }

    size_t Scene::getTotalGaussianCount() const {
        size_t total = 0;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::SPLAT && isNodeEffectivelyVisible(node->id)) {
                const auto* model = effectiveModel(*node);
                total += model ? static_cast<size_t>(model->size()) : 0;
            }
        }
        return total;
    }

    size_t Scene::getSelectionGaussianCount() const {
        size_t total = 0;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::SPLAT) {
                const auto* model = effectiveModel(*node);
                total += model ? static_cast<size_t>(model->size())
                               : node->gaussian_count.load(std::memory_order_acquire);
            }
        }
        return total;
    }

    size_t Scene::getSelectionCapacity(
        const SelectionDomain domain) const {
        return currentSelectionCapacity(domain);
    }

    size_t Scene::nodeSelectionCapacity(
        const SceneNode& node,
        const SelectionDomain domain) const {
        if (domain == SelectionDomain::Splat) {
            if (node.type != NodeType::SPLAT)
                return 0;
            const auto* model = effectiveModel(node);
            return model ? static_cast<size_t>(model->size())
                         : node.gaussian_count.load(std::memory_order_acquire);
        }
        if (domain == SelectionDomain::PointCloud &&
            node.type == NodeType::POINTCLOUD) {
            const auto* point_cloud = effectivePointCloud(node);
            const auto count = point_cloud ? point_cloud->size() : 0;
            return count > 0 ? static_cast<size_t>(count) : 0;
        }
        return 0;
    }

    void Scene::validateConsolidatedSelectionTopology() const {
        if (!consolidated_) {
            return;
        }

        const auto fail = [](std::string message) -> void {
            LOG_ERROR("Selection slice capture rejected inconsistent consolidated topology: {}", message);
            throw SelectionTopologyError(std::move(message));
        };

        if (!cached_combined_) {
            fail("combined model is missing");
        }
        if (consolidated_node_slots_.empty()) {
            fail("consolidated slot table is empty");
        }

        // A removed node leaves a tombstone until the background compaction
        // drops its rows. The selection mask already excludes those rows, and
        // the live slots keep nodes_ order, so tombstones only pad the combined
        // model.
        size_t node_cursor = 0;
        size_t slot_gaussians = 0;
        size_t tombstone_gaussians = 0;
        for (const auto& slot : consolidated_node_slots_) {
            if (slot.id == NULL_NODE) {
                tombstone_gaussians += slot.gaussian_count;
                continue;
            }

            while (node_cursor < nodes_.size() && nodes_[node_cursor]->id != slot.id) {
                const auto& skipped = nodes_[node_cursor];
                if (skipped->type == NodeType::SPLAT &&
                    skipped->gaussian_count.load(std::memory_order_acquire) > 0) {
                    fail("SPLAT node '" + skipped->name + "' is missing from the ordered slot table");
                }
                ++node_cursor;
            }
            if (node_cursor == nodes_.size()) {
                fail("slot node id " + std::to_string(slot.id) + " is absent or out of nodes_ order");
            }

            const auto& node = nodes_[node_cursor];
            if (node->type != NodeType::SPLAT) {
                fail("slot node '" + node->name + "' is not a SPLAT");
            }
            const size_t node_gaussians = node->gaussian_count.load(std::memory_order_acquire);
            if (slot.gaussian_count != node_gaussians) {
                fail("slot count for node '" + node->name + "' is " +
                     std::to_string(slot.gaussian_count) + ", node count is " +
                     std::to_string(node_gaussians));
            }
            slot_gaussians += slot.gaussian_count;
            ++node_cursor;
        }

        for (; node_cursor < nodes_.size(); ++node_cursor) {
            const auto& node = nodes_[node_cursor];
            if (node->type == NodeType::SPLAT &&
                node->gaussian_count.load(std::memory_order_acquire) > 0) {
                fail("SPLAT node '" + node->name + "' trails the ordered slot table");
            }
        }

        const size_t canonical_gaussians = getSelectionGaussianCount();
        if (slot_gaussians != canonical_gaussians) {
            fail("ordered slot total is " + std::to_string(slot_gaussians) +
                 ", canonical nodes_ total is " + std::to_string(canonical_gaussians));
        }
        if (static_cast<size_t>(cached_combined_->size()) != slot_gaussians + tombstone_gaussians) {
            fail("combined model size is " + std::to_string(cached_combined_->size()) +
                 ", ordered slot total is " + std::to_string(slot_gaussians) + " plus " +
                 std::to_string(tombstone_gaussians) + " removed");
        }
    }

    Scene::PerNodeSelectionSlices Scene::capturePerNodeSelectionSlices() const {
        return capturePerNodeSelectionSlices(SelectionDomain::Splat);
    }

    Scene::PerNodeSelectionSlices Scene::capturePerNodeSelectionSlices(
        const SelectionDomain domain) const {
        if (domain == SelectionDomain::Splat) {
            validateConsolidatedSelectionTopology();
        }

        const size_t expected_size = currentSelectionCapacity(domain);
        const auto mask = getSelectionMask(domain);
        if (!mask || !mask->is_valid() || mask->ndim() != 1 || mask->numel() != expected_size) {
            return {};
        }

        PerNodeSelectionSlices result;
        size_t offset = 0;
        for (const auto& node : nodes_) {
            const size_t node_capacity =
                nodeSelectionCapacity(*node, domain);
            if (node_capacity == 0) {
                continue;
            }

            const size_t end = offset + node_capacity;
            assert(end <= expected_size);
            auto slice = mask->slice(0, offset, end);
            if (slice.count_nonzero() > 0) {
                assert(!node->uuid.is_nil());
                result.emplace(node->uuid, slice.clone());
            }
            offset = end;
        }
        assert(offset == expected_size);
        return result;
    }

    void Scene::applyPerNodeSelectionSlices(const PerNodeSelectionSlices& slices) {
        applyPerNodeSelectionSlices(SelectionDomain::Splat, slices);
    }

    void Scene::applyPerNodeSelectionSlices(
        const SelectionDomain domain,
        const PerNodeSelectionSlices& slices) {
        const size_t expected_size = currentSelectionCapacity(domain);
        if (expected_size == 0) {
            setSelectionMask(domain, nullptr);
            return;
        }

        const auto first_valid = std::find_if(slices.begin(), slices.end(), [](const auto& item) {
            return item.second.is_valid();
        });
        if (first_valid == slices.end()) {
            setSelectionMask(domain, nullptr);
            return;
        }

        const Device output_device = first_valid->second.device();
        auto output = Tensor::zeros({expected_size}, output_device, DataType::UInt8);
        size_t offset = 0;
        for (const auto& node : nodes_) {
            const size_t node_capacity =
                nodeSelectionCapacity(*node, domain);
            if (node_capacity == 0) {
                continue;
            }

            const size_t end = offset + node_capacity;
            assert(end <= expected_size);

            const auto slice_it = slices.find(node->uuid);
            if (slice_it != slices.end() && slice_it->second.is_valid()) {
                const size_t slice_elements = slice_it->second.numel();
                const size_t copy_elements =
                    std::min(node_capacity, slice_elements);
                if (slice_elements != node_capacity) {
                    LOG_WARN("Selection slice length mismatch for node '{}' (uuid={}): range has {}, "
                             "slice has {}; copying {} and zero-filling the remainder",
                             node->name,
                             node->uuid.to_string(),
                             node_capacity,
                             slice_elements,
                             copy_elements);
                }
                if (copy_elements > 0) {
                    auto source = slice_it->second.to(output_device).to(DataType::UInt8).contiguous();
                    if (source.ndim() != 1) {
                        source = source.reshape(
                            TensorShape{slice_elements});
                    }
                    output.slice(0, offset, offset + copy_elements).copy_from(source.slice(0, 0, copy_elements));
                }
            }
            offset = end;
        }
        assert(offset == expected_size);
        setSelectionMask(
            domain,
            std::make_shared<Tensor>(std::move(output)));
    }

    void Scene::resizeSelectionIfSizeMismatch(
        const SelectionDomain domain,
        const size_t expected_size) {
        std::shared_ptr<lfs::core::Tensor> replacement;
        bool changed = false;
        bool has_selection = false;
        int selection_count = 0;
        {
            std::unique_lock lock(selection_mutex_);
            auto& domain_mask =
                domain == SelectionDomain::Splat
                    ? selection_mask_
                    : point_cloud_selection_mask_;
            auto& domain_has_selection =
                domain == SelectionDomain::Splat
                    ? has_selection_
                    : has_point_cloud_selection_;
            if (domain_mask && domain_mask->is_valid() &&
                domain_mask->numel() != expected_size) {
                LOG_WARN(
                    "Resizing {} selection mask after topology change: "
                    "scene has {}, mask has {}",
                    domain == SelectionDomain::Splat ? "splat"
                                                     : "point-cloud",
                    expected_size,
                    domain_mask->numel());
                if (expected_size > 0) {
                    auto normalized = lfs::core::Tensor::zeros(
                        {expected_size},
                        domain_mask->device(),
                        domain_mask->dtype());
                    const size_t copy_count =
                        std::min(expected_size, domain_mask->numel());
                    if (copy_count > 0 && domain_mask->ndim() == 1) {
                        normalized.slice(0, 0, copy_count).copy_from(domain_mask->slice(0, 0, copy_count));
                    }
                    replacement = std::make_shared<lfs::core::Tensor>(std::move(normalized));
                    domain_mask = replacement;
                    selection_count =
                        static_cast<int>(
                            domain_mask->ne(0)
                                .to(core::DataType::Float32)
                                .sum_scalar());
                    has_selection = selection_count > 0;
                    domain_has_selection = has_selection;
                } else {
                    domain_mask.reset();
                    selection_count = 0;
                    has_selection = false;
                    domain_has_selection = false;
                }
                changed = true;
            }
            if (changed) {
                selected_count_valid_ = false;
            }
        }

        if (changed) {
            pending_mutations_ |= static_cast<uint32_t>(MutationType::SELECTION_CHANGED);
            events::state::SelectionChanged{
                .has_selection = has_selection,
                .count = selection_count}
                .emit();
        }
    }

    size_t Scene::currentSelectionCapacity() const {
        return currentSelectionCapacity(SelectionDomain::Splat);
    }

    size_t Scene::currentSelectionCapacity(
        const SelectionDomain domain) const {
        if (domain == SelectionDomain::Splat) {
            return getSelectionGaussianCount();
        }

        size_t total = 0;
        for (const auto& node : nodes_) {
            const size_t count =
                nodeSelectionCapacity(*node, domain);
            if (count > std::numeric_limits<size_t>::max() - total) {
                throw SelectionTopologyError(
                    "Point-cloud selection capacity overflows size_t");
            }
            total += count;
        }
        return total;
    }

    lfs::core::Tensor Scene::liveSelectionMask(const size_t expected_size,
                                               const Device device,
                                               const DataType dtype) const {
        uint64_t revision = 1469598103934665603ull;
        const auto mix_revision = [&revision](const auto value) {
            revision ^= static_cast<uint64_t>(std::hash<std::uintptr_t>{}(
                reinterpret_cast<std::uintptr_t>(value)));
            revision *= 1099511628211ull;
        };
        const auto mix_integer = [&revision](const uint64_t value) {
            revision ^= value + 0x9e3779b97f4a7c15ull + (revision << 6u) + (revision >> 2u);
        };

        const SplatData* revision_model = nullptr;
        if (consolidated_) {
            const auto* const combined = getCombinedModel();
            revision_model = combined;
            mix_revision(combined);
            mix_integer(combined ? combined->deleted_mask_version() : 0);
            mix_integer(combined && combined->has_deleted_mask() ? 1 : 0);
        } else {
            for (const auto& node : nodes_) {
                if (node->type != NodeType::SPLAT) {
                    continue;
                }
                const auto* model = effectiveModel(*node);
                mix_revision(model);
                mix_integer(model ? model->deleted_mask_version() : 0);
                mix_integer(model && model->has_deleted_mask() ? 1 : 0);
            }
        }

        if (cached_live_selection_mask_.is_valid() &&
            cached_live_selection_size_ == expected_size &&
            cached_live_selection_device_ == device &&
            cached_live_selection_dtype_ == dtype &&
            cached_live_selection_model_ == revision_model &&
            cached_live_selection_revision_ == revision) {
            return cached_live_selection_mask_;
        }

        Tensor live = Tensor::ones({expected_size}, device, dtype);
        if (expected_size == 0) {
            cached_live_selection_mask_ = live;
            cached_live_selection_size_ = expected_size;
            cached_live_selection_device_ = device;
            cached_live_selection_dtype_ = dtype;
            cached_live_selection_model_ = revision_model;
            cached_live_selection_revision_ = revision;
            return live;
        }

        if (consolidated_) {
            const auto* combined = getCombinedModel();
            if (combined &&
                combined->has_deleted_mask() &&
                combined->deleted().numel() == expected_size) {
                live = combined->deleted().logical_not().to(device).to(dtype);
            }
        } else {
            size_t offset = 0;
            for (const auto& node : nodes_) {
                if (node->type != NodeType::SPLAT) {
                    continue;
                }

                const auto* model = effectiveModel(*node);
                const size_t node_size = model
                                             ? static_cast<size_t>(model->size())
                                             : node->gaussian_count.load(std::memory_order_acquire);
                const size_t node_end = offset + node_size;
                if (node_end > expected_size) {
                    break;
                }

                if (model && model->has_deleted_mask() && model->deleted().numel() == node_size) {
                    live.slice(0, offset, node_end)
                        .copy_from(model->deleted().logical_not().to(device).to(dtype));
                }

                offset = node_end;
            }
        }

        cached_live_selection_mask_ = live;
        cached_live_selection_size_ = expected_size;
        cached_live_selection_device_ = device;
        cached_live_selection_dtype_ = dtype;
        cached_live_selection_model_ = revision_model;
        cached_live_selection_revision_ = revision;
        return live;
    }

    std::shared_ptr<lfs::core::Tensor> Scene::normalizeSelectionMask(
        std::shared_ptr<lfs::core::Tensor> mask,
        const size_t expected_size,
        size_t* selected_count) const {
        if (selected_count) {
            *selected_count = 0;
        }
        if (!mask || !mask->is_valid() || mask->numel() == 0) {
            return nullptr;
        }

        if (mask->numel() != expected_size) {
            const auto* visible_model = getCombinedModel();
            const auto visible_indices = getVisibleSelectionIndices();
            if (visible_model && static_cast<size_t>(visible_model->size()) == mask->numel() &&
                visible_indices && visible_indices->is_valid() && visible_indices->numel() == mask->numel()) {
                auto expanded = lfs::core::Tensor::zeros({expected_size}, mask->device(), mask->dtype());
                expanded.index_copy_(0, *visible_indices, *mask);
                mask = std::make_shared<lfs::core::Tensor>(std::move(expanded));
            } else {
                LOG_WARN("Ignoring selection_mask with stale size: scene has {}, mask has {}",
                         expected_size, mask->numel());
                return nullptr;
            }
        }

        bool has_deleted_rows = false;
        if (consolidated_) {
            const auto* const combined = getCombinedModel();
            has_deleted_rows = combined && combined->has_deleted_mask() &&
                               combined->deleted().numel() == expected_size;
        } else {
            has_deleted_rows = std::ranges::any_of(nodes_, [this](const auto& node) {
                const auto* model = effectiveModel(*node);
                return node->type == NodeType::SPLAT && model && model->has_deleted_mask();
            });
        }
        if (has_deleted_rows) {
            const auto live = liveSelectionMask(expected_size, mask->device(), mask->dtype());
            mask->and_live_(live);
        }
        if (selected_count) {
            *selected_count = mask->count_nonzero();
            if (*selected_count == 0) {
                return nullptr;
            }
        }
        return mask;
    }

    std::vector<const SceneNode*> Scene::getNodes() const {
        std::vector<const SceneNode*> result;
        result.reserve(nodes_.size());
        for (const auto& node : nodes_) {
            result.push_back(node.get());
        }
        return result;
    }

    bool Scene::hasVisibleTemporalSplats() const {
        return std::ranges::any_of(nodes_, [&](const auto& node) {
            return node->model && node->model->temporal_time_range.has_value() && isNodeEffectivelyVisible(node->id);
        });
    }

    std::vector<const SceneNode*> Scene::getVisibleNodes() const {
        std::vector<const SceneNode*> visible;
        for (const auto& node : nodes_) {
            if (effectiveModel(*node) && isNodeEffectivelyVisible(node->id)) {
                visible.push_back(node.get());
            }
        }
        return visible;
    }

    std::vector<Scene::VisibleSplatNodeSlot> Scene::getVisibleSplatNodeSlots() const {
        std::vector<VisibleSplatNodeSlot> visible;

        if (const auto slot_ids = (model_cache_valid_.load(std::memory_order_acquire) ? retainedModelSlotIds() : std::span<const NodeId>{}); !slot_ids.empty()) {
            visible.reserve(slot_ids.size());
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                const auto* node = getNodeById(slot_ids[i]);
                if (node && node->type == NodeType::SPLAT &&
                    effectiveModel(*node) && effectiveModel(*node)->size() > 0 &&
                    isNodeEffectivelyVisible(node->id))
                    visible.push_back({.node = node, .slot_index = i});
            }
            return visible;
        }

        if (consolidated_ && !consolidated_node_slots_.empty()) {
            visible.reserve(consolidated_node_slots_.size());
            for (size_t slot_index = 0; slot_index < consolidated_node_slots_.size(); ++slot_index) {
                const auto& slot = consolidated_node_slots_[slot_index];
                const auto* node = slot.id == NULL_NODE ? nullptr : getNodeById(slot.id);
                if (!node || node->type != NodeType::SPLAT ||
                    slot.gaussian_count == 0 ||
                    !isNodeEffectivelyVisible(node->id)) {
                    continue;
                }
                visible.push_back({.node = node, .slot_index = slot_index});
            }
            return visible;
        }

        size_t slot_index = 0;
        for (const auto& node : nodes_) {
            if (node->type != NodeType::SPLAT || !effectiveModel(*node) ||
                !isNodeEffectivelyVisible(node->id)) {
                continue;
            }
            visible.push_back({.node = node.get(), .slot_index = slot_index});
            ++slot_index;
        }
        return visible;
    }

    std::vector<Scene::VisibleSplatNodeSlot> Scene::getCombinedSplatNodeSlots(const SplatData* expected_model) const {
        if (expected_model && expected_model != (single_node_model_ ? single_node_model_ : cached_combined_.get()))
            return {};
        if (consolidated_ && !consolidated_node_slots_.empty()) {
            std::vector<VisibleSplatNodeSlot> slots;
            slots.reserve(consolidated_node_slots_.size());
            for (size_t slot_index = 0; slot_index < consolidated_node_slots_.size(); ++slot_index) {
                const auto id = consolidated_node_slots_[slot_index].id;
                slots.push_back({.node = id == NULL_NODE ? nullptr : getNodeById(id), .slot_index = slot_index});
            }
            return slots;
        }
        if (single_node_model_) {
            const auto* node = single_node_id_ == NULL_NODE ? nullptr : getNodeById(single_node_id_);
            return {{.node = node, .slot_index = 0}};
        }
        if (cached_combined_ && !cached_combined_node_ids_.empty()) {
            std::vector<VisibleSplatNodeSlot> slots;
            slots.reserve(cached_combined_node_ids_.size());
            for (size_t slot_index = 0; slot_index < cached_combined_node_ids_.size(); ++slot_index) {
                slots.push_back({.node = getNodeById(cached_combined_node_ids_[slot_index]), .slot_index = slot_index});
            }
            return slots;
        }
        return expected_model ? std::vector<VisibleSplatNodeSlot>{} : getVisibleSplatNodeSlots();
    }

    std::shared_ptr<SplatData> Scene::SplatSnapshot::materialize() const {
        if (!data || row_offset > data->size() || row_count > data->size() - row_offset)
            throw std::runtime_error("Invalid scene snapshot range.");
        if (data->lod_tree && data->lod_tree->has_tree()) {
            if (row_offset != 0 || row_count != data->size())
                throw std::runtime_error("An LOD model snapshot must cover the whole model.");
            auto leaves = extract_lod_leaves(*data);
            if (!leaves)
                throw std::runtime_error(std::format("Cannot capture the LOD model: {}", lfs::format_for_developer(leaves.error())));
            auto flat = std::make_shared<SplatData>(std::move(*leaves));
            flat->set_active_sh_degree(std::clamp(active_sh_degree, 0, flat->get_max_sh_degree()));
            flat->set_antialiased(antialiased);
            return flat;
        }
        if (row_offset == 0 && row_count == data->size() &&
            active_sh_degree == data->get_active_sh_degree() &&
            antialiased == data->is_antialiased())
            return data;
        std::optional<GpuBackendScope> backend_scope;
        if (const auto backend = gpu_backend_of(data->means_raw()))
            backend_scope.emplace(*backend);
        if (data->means_raw().device() == Device::GPU && !data->has_deleted_mask() &&
            row_count > 0 && row_count < data->size()) {
            const auto slice = [&](const Tensor& t) { return t.slice(0, row_offset, row_offset + row_count).contiguous().clone(); };
            const uint32_t rest = static_cast<uint32_t>(data->max_sh_coeffs_rest());
            const bool quantized = sh_value_quant::enabled();
            Tensor sh, bounds;
            if (rest && data->shN_raw().is_valid() && data->shN_raw().numel()) {
                sh = Tensor::empty({quantized ? sh_value_quant::sh_value_u16_count(row_count, rest) : sh_swizzled_float_count(row_count, rest)},
                                   Device::GPU, quantized ? DataType::Float16 : DataType::Float32);
                if (quantized)
                    bounds = Tensor::empty({sh_value_quant::n_bounds_for_prims(row_count) * 2}, Device::GPU);
                sh_codec(data->shN_raw(), sh,
                         {.source_format = sh_storage_format(data->shN_raw(), data->shN_value_bounds()),
                          .destination_format = quantized ? ShFormat::Q16 : ShFormat::Float32,
                          .source_rows = size_t(data->size()),
                          .destination_rows = row_count,
                          .count = row_count,
                          .source_rest = rest,
                          .destination_rest = rest,
                          .source_offset = row_offset},
                         nullptr, data->shN_value_quantized() ? &data->shN_value_bounds() : nullptr, quantized ? &bounds : nullptr);
            }
            auto result = std::make_shared<SplatData>(data->get_max_sh_degree(), slice(data->means_raw()), slice(data->sh0_raw()),
                                                      std::move(sh), slice(data->scaling_raw()), slice(data->rotation_raw()), slice(std::as_const(*data).opacity_raw()),
                                                      data->get_scene_scale(), SplatData::ShNLayout::Swizzled);
            result->set_active_sh_degree(active_sh_degree, std::move(bounds));
            result->set_antialiased(antialiased);
            if (data->has_linear_opacity())
                result->set_opacity_linear(slice(data->opacity_linear_raw()));
            return result;
        }
        auto keep = Tensor::zeros_bool({static_cast<size_t>(data->size())}, data->means_raw().device());
        if (row_count > 0)
            keep.slice(0, row_offset, row_offset + row_count).copy_from(Tensor::ones_bool({row_count}, data->means_raw().device()));
        if (data->has_deleted_mask())
            keep = keep.logical_and(data->deleted().logical_not());
        auto extracted = std::make_shared<SplatData>(extract_by_mask(*data, keep));
        extracted->set_active_sh_degree(std::clamp(active_sh_degree, 0, extracted->get_max_sh_degree()));
        extracted->set_antialiased(antialiased);
        return extracted;
    }

    std::vector<Scene::SplatSnapshot> Scene::snapshotVisibleSplats() const {
        std::optional<std::shared_lock<std::shared_mutex>> live_lock;
        if (auto* mutex = liveModelMutex(); mutex && live_model_lock_depth() == 0)
            live_lock.emplace(*mutex);
        // Scene mutation is excluded by the caller's UI safe point. Keep the
        // trainer exclusion until the copy fence has completed too.
        noteLiveModelLockAcquired();
        struct LockDepthGuard {
            const Scene& scene;
            ~LockDepthGuard() { scene.noteLiveModelLockReleased(); }
        } depth_guard{*this};
        const auto visible = getVisibleSplatNodeSlots();
        if (visible.empty())
            return {};
        const auto* combined = consolidated_ ? getCombinedModel() : nullptr;
        if (consolidated_ && !combined)
            throw std::runtime_error("The consolidated scene is not ready to capture.");
        std::array<size_t, kGpuBackendCount> device_bytes{};
        const auto count_bytes = [&](const SplatData& model) {
            for (const auto* tensor : std::array<const Tensor*, 10>{
                     &model.means_raw(), &model.sh0_raw(), &model.shN_raw(), &model.shN_value_bounds(),
                     &model.scaling_raw(), &model.rotation_raw(), &model.opacity_raw(), &model.deleted(),
                     &model._densification_info, &model._max_screen_share}) {
                const auto backend = gpu_backend_of(*tensor);
                if (!backend)
                    continue;
                auto& bytes = device_bytes[static_cast<size_t>(*backend)];
                if (tensor->bytes() > std::numeric_limits<size_t>::max() - bytes)
                    throw std::runtime_error("The scene snapshot is too large.");
                bytes += tensor->bytes();
            }
        };
        if (combined)
            count_bytes(*combined);
        else
            for (const auto& slot : visible)
                count_bytes(*effectiveModel(*slot.node));
        for (size_t i = 0; i < device_bytes.size(); ++i) {
            if (!device_bytes[i])
                continue;
            const OperationMemoryPlan plan{.operation = "Scene splat snapshot", .persistent_device_bytes = device_bytes[i]};
            const auto domain = device_memory_domain(kGpuBackends[i]);
            if (!MemoryPressureCoordinator::instance().preflight(plan, domain).ok)
                throw std::runtime_error("There is not enough free graphics memory to prepare this scene. Free some memory and retry.");
        }

        std::vector<SplatSnapshot> result;
        result.reserve(visible.size());
        std::shared_ptr<SplatData> combined_copy;
        std::vector<size_t> offsets;
        // Keep completed copies alive until all queued reads have settled,
        // including when another allocation fails partway through capture.
        TensorCompletion completion;
        for (size_t i = 0; i < device_bytes.size(); ++i)
            if (device_bytes[i])
                completion.include(kGpuBackends[i]);
        const auto copy_model = [&](const SplatData& model) {
            std::optional<GpuBackendScope> backend_scope;
            if (const auto backend = gpu_backend_of(model.means_raw()))
                backend_scope.emplace(*backend);
            return std::make_shared<SplatData>(model.clone());
        };
        if (combined) {
            combined_copy = copy_model(*combined);
            size_t offset = 0;
            for (const auto& slot : consolidated_node_slots_) {
                offsets.push_back(offset);
                offset += slot.gaussian_count;
            }
        }
        for (const auto& visible_slot : visible) {
            const auto& node = *visible_slot.node;
            if (combined_copy) {
                const auto& slot = consolidated_node_slots_[visible_slot.slot_index];
                result.push_back({combined_copy, getWorldTransform(node.id), offsets[visible_slot.slot_index],
                                  slot.gaussian_count, slot.active_sh_degree >= 0 ? slot.active_sh_degree : combined->get_active_sh_degree(),
                                  slot.antialiased});
            } else {
                const auto* model = effectiveModel(node);
                auto copy = copy_model(*model);
                copy->set_frozen_ranges(model->frozen_ranges());
                result.push_back({std::move(copy), getWorldTransform(node.id), 0,
                                  static_cast<size_t>(model->size()), model->get_active_sh_degree(),
                                  model->is_antialiased()});
            }
        }
        // Also drains partial copies on failure before editing/training resumes.
        completion.wait();
        return result;
    }

    std::vector<std::shared_ptr<const lfs::core::Camera>> Scene::getVisibleCameras() const {
        return *getVisibleCamerasCached();
    }

    bool Scene::isCameraVisibleInViewport(const SceneNode& node) const {
        if (node.type != NodeType::CAMERA || !node.camera)
            return false;
        const auto seconds = node.camera->capture_seconds();
        return (!seconds || !temporal_camera_frame_ || seconds == temporal_camera_frame_) &&
               isNodeEffectivelyVisible(node.id);
    }

    std::shared_ptr<const std::vector<std::shared_ptr<const lfs::core::Camera>>>
    Scene::getVisibleCamerasCached() const {
        const std::uint64_t render_generation = render_generation_.load(std::memory_order_acquire);
        std::lock_guard lock(camera_cache_mutex_);
        if (cached_visible_cameras_ &&
            cached_visible_cameras_render_generation_ == render_generation &&
            cached_visible_cameras_camera_list_generation_ == camera_list_generation_) {
            return cached_visible_cameras_;
        }

        auto cameras = std::make_shared<std::vector<std::shared_ptr<const lfs::core::Camera>>>();
        cameras->reserve(nodes_.size());
        for (const auto& node : nodes_) {
            if (isCameraVisibleInViewport(*node)) {
                cameras->push_back(node->camera);
            }
        }
        cached_visible_cameras_ = std::move(cameras);
        cached_visible_cameras_render_generation_ = render_generation;
        cached_visible_cameras_camera_list_generation_ = camera_list_generation_;
        return cached_visible_cameras_;
    }

    void Scene::setTemporalCameraFrame(const std::optional<double> seconds) {
        std::lock_guard lock(camera_cache_mutex_);
        if (temporal_camera_frame_ != seconds) {
            temporal_camera_frame_ = seconds;
            cached_visible_cameras_.reset();
        }
    }

    std::optional<double> Scene::temporalCameraFrame() const {
        std::lock_guard lock(camera_cache_mutex_);
        return temporal_camera_frame_;
    }

    std::vector<glm::mat4> Scene::getVisibleCameraSceneTransforms() const {
        std::lock_guard lock(camera_cache_mutex_);
        std::vector<glm::mat4> result;
        for (const auto& node : nodes_) {
            if (isCameraVisibleInViewport(*node)) {
                result.push_back(getWorldTransform(node->id));
            }
        }
        return result;
    }

    std::unordered_set<int> Scene::getTrainingDisabledCameraUids() const {
        std::unordered_set<int> result;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && !node->training_enabled) {
                result.insert(node->camera->uid());
            }
        }
        return result;
    }

    bool Scene::isCameraTrainingEnabled(const int uid) const {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid) {
                return node->training_enabled;
            }
        }
        return true;
    }

    const SceneNode* Scene::getNode(const std::string& name) const {
        auto it = name_to_id_.find(name);
        if (it == name_to_id_.end())
            return nullptr;
        return getNodeById(it->second);
    }

    SceneNode* Scene::getMutableNode(const std::string& name) {
        auto it = name_to_id_.find(name);
        if (it == name_to_id_.end())
            return nullptr;
        invalidateCache();
        return getNodeById(it->second);
    }

    NodeId Scene::getNodeIdByName(const std::string& name) const {
        auto it = name_to_id_.find(name);
        return (it != name_to_id_.end()) ? it->second : NULL_NODE;
    }

    void Scene::setCombinedModelAllocator(SplatTensorAllocator allocator) {
        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        combined_model_allocator_ = std::move(allocator);
        model_cache_valid_.store(false, std::memory_order_release);
        publishRenderInvalidation();
    }

    void Scene::rebuildModelCacheIfNeeded() const {
        rebuildModelCacheIfNeeded(false);
    }

    void Scene::rebuildModelCacheIfNeeded(const bool include_hidden_splats) const {
        if (!include_hidden_splats && model_cache_valid_.load(std::memory_order_acquire))
            return;

        // Permanent E1-class: while a trainer owns this scene (live_model_mutex_
        // wired), Dataset training serves the live model via getTrainingModel()
        // and status uses topology atomics. Rebuilding a combined cache from the
        // live training SplatData races shN float-workspace swap+trim even under
        // try-lock (async copy can outlive the CPU lock). Defer combined rebuild
        // until the trainer detaches (mutex cleared). Consolidation (include
        // hidden) still rebuilds under the step-boundary lock below.
        if (!include_hidden_splats && liveModelMutex() != nullptr &&
            !training_model_node_.empty()) {
            // Point single-node cache at the training model without copying SH.
            if (const auto* node = getNode(training_model_node_); node && node->model) {
                single_node_model_ = node->model.get();
                single_node_id_ = node->id;
                cached_combined_.reset();
                cached_combined_includes_hidden_ = false;
                cached_combined_node_ids_.clear();
                cached_transform_indices_.reset();
                model_cache_valid_.store(true, std::memory_order_release);
                transform_cache_valid_.store(false, std::memory_order_release);
            }
            return;
        }

        // One-lock: serialize live-model reads with trainer densify commit/trim
        // and the cadenced preview path (Trainer::render_mutex_). Nested acquires
        // on the same thread (preview already holds shared + noteLiveModelLock*)
        // are skipped. Prefer try_to_lock so status/UI never stalls densify; if
        // densify holds exclusive, leave the cache invalid and retry next tick.
        std::shared_lock<std::shared_mutex> live_lock;
        if (std::shared_mutex* const live_mu = liveModelMutex()) {
            if (live_model_lock_depth() == 0) {
                live_lock = std::shared_lock<std::shared_mutex>(*live_mu, std::try_to_lock);
                if (!live_lock.owns_lock()) {
                    // Densify exclusive held: skip rebuild this tick.
                    return;
                }
            }
        }

        std::lock_guard<std::mutex> lock(combined_model_mutex_);
        if (!include_hidden_splats && model_cache_valid_.load(std::memory_order_acquire))
            return;

        if (!include_hidden_splats && consolidated_ && cached_combined_) {
            cached_visible_selection_indices_.reset();
            invalidateVisibleSelectionMaskCache();
            rebuildConsolidatedTransformIndices();
            const bool has_deleted =
                cached_combined_->has_deleted_mask() && cached_combined_->deleted_count() > 0;
            const auto deleted_host =
                has_deleted ? cached_combined_->deleted().cpu().to_vector_bool() : std::vector<bool>{};
            cached_combined_->set_antialiased(compute_slot_antialiased(
                consolidated_node_slots_, deleted_host, static_cast<size_t>(cached_combined_->size()), true));
            model_cache_valid_.store(true, std::memory_order_release);
            return;
        }

        LOG_DEBUG("Rebuilding combined model cache{}", include_hidden_splats ? " for consolidation" : "");

        single_node_model_ = nullptr;

        std::vector<const SceneNode*> visible_nodes;
        std::vector<size_t> visible_selection_offsets;
        size_t full_selection_count = 0;
        for (const auto& node : nodes_) {
            if (node->type != NodeType::SPLAT) {
                continue;
            }

            const auto* model = effectiveModel(*node);
            const size_t node_size = model
                                         ? static_cast<size_t>(model->size())
                                         : node->gaussian_count.load(std::memory_order_acquire);
            if (model && node_size == 0)
                continue;
            if (model && (include_hidden_splats || isNodeEffectivelyVisible(node->id))) {
                visible_nodes.push_back(node.get());
                visible_selection_offsets.push_back(full_selection_count);
            }
            full_selection_count += node_size;
        }

        LOG_DEBUG("rebuildModelCache: {} {} of {} nodes",
                  visible_nodes.size(),
                  include_hidden_splats ? "loaded" : "visible",
                  nodes_.size());

        if (visible_nodes.empty()) {
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
            cached_combined_node_ids_.clear();
            single_node_model_ = nullptr;
            single_node_id_ = NULL_NODE;
            cached_transform_indices_.reset();
            cached_visible_selection_indices_.reset();
            invalidateVisibleSelectionMaskCache();
            model_cache_valid_.store(true, std::memory_order_release);
            transform_cache_valid_.store(false, std::memory_order_release);
            return;
        }

        if (!include_hidden_splats && visible_nodes.size() == 1) {
            const auto* node = visible_nodes[0];
            single_node_model_ = effectiveModel(*node);
            single_node_id_ = node->id;
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
            cached_combined_node_ids_.clear();
            cached_transform_indices_.reset();
            cached_visible_selection_indices_.reset();
            single_node_selection_offset_ = visible_selection_offsets[0];
            single_node_full_selection_count_ = full_selection_count;

            const size_t n = static_cast<size_t>(single_node_model_->size());
            invalidateVisibleSelectionMaskCache();

            LOG_DEBUG("Single node: {} ({} gaussians)", node->name, n);
            model_cache_valid_.store(true, std::memory_order_release);
            transform_cache_valid_.store(false, std::memory_order_release);
            return;
        }

        std::vector<CombinedModelBuildInput> inputs;
        inputs.reserve(nodes_.size());
        size_t selection_offset = 0;
        for (const auto& node : nodes_) {
            if (node->type != NodeType::SPLAT) {
                continue;
            }
            const auto* model = effectiveModel(*node);
            const size_t node_size = model
                                         ? static_cast<size_t>(model->size())
                                         : node->gaussian_count.load(std::memory_order_acquire);
            if (model && node_size == 0)
                continue;
            if (node->evaluated_model) {
                inputs.push_back({node->evaluated_model,
                                  include_hidden_splats || isNodeEffectivelyVisible(node->id),
                                  selection_offset});
            } else if (node->model) {
                inputs.push_back({borrowCombinedModel(node->model.get()),
                                  include_hidden_splats || isNodeEffectivelyVisible(node->id),
                                  selection_offset,
                                  node->id});
            }
            selection_offset += node_size;
        }

        // Rebuild the exact same tensor set as the worker. The single-node
        // alias above remains the zero-copy fast path; only multi-node scenes
        // reach this concatenation helper.
        const auto built = buildCombinedModelCache(
            std::move(inputs), full_selection_count, combined_model_allocator_,
            render_generation_.load(std::memory_order_acquire), include_hidden_splats);
        cached_combined_ = built.model;
        cached_combined_node_ids_.clear();
        for (const auto& input : built.inputs) {
            if (input.model && (include_hidden_splats || input.visible)) {
                cached_combined_node_ids_.push_back(input.node_id);
            }
        }
        cached_transform_indices_ = built.transform_indices;
        cached_visible_selection_indices_ = built.visible_selection_indices;
        cached_combined_includes_hidden_ = include_hidden_splats;
        invalidateVisibleSelectionMaskCache();
        if (built.needs_memory_pool_trim) {
            Tensor::trim_memory_pool();
        }

        // Epoch fence: any CUDA copies from live training tensors must complete
        // before this function returns and drops live_model / combined locks.
        // Otherwise post-refine trim_memory_pool can decommit a float workspace
        // still referenced by in-flight rebuild kernels.
#if LFS_HAS_CUDA
        if (liveModelMutex() != nullptr) {
            const cudaError_t sync_err = cudaDeviceSynchronize();
            if (sync_err != cudaSuccess) {
                LOG_ERROR("rebuildModelCacheIfNeeded stream fence failed: {} ({})",
                          cudaGetErrorName(sync_err), cudaGetErrorString(sync_err));
            }
        }
#endif

        model_cache_valid_.store(true, std::memory_order_release);
        transform_cache_valid_.store(false, std::memory_order_release);
    }

    std::span<const NodeId> Scene::retainedModelSlotIds() const {
        if (consolidated_)
            return {};
        if (model_cache_valid_.load(std::memory_order_acquire))
            return cached_combined_ && cached_combined_includes_hidden_
                       ? std::span<const NodeId>(cached_combined_node_ids_)
                       : std::span<const NodeId>{};
        if (!combinedModelBuildPending())
            return {};
        if (single_node_model_)
            return {&single_node_id_, 1};
        if (cached_combined_)
            return cached_combined_node_ids_;
        return {};
    }

    void Scene::rebuildTransformCacheIfNeeded() const {
        if (transform_cache_valid_.load(std::memory_order_acquire))
            return;

        cached_transforms_.clear();
        if (const auto slot_ids = retainedModelSlotIds(); !slot_ids.empty()) {
            cached_transforms_.reserve(slot_ids.size());
            for (const NodeId id : slot_ids) {
                cached_transforms_.push_back(getNodeById(id) ? getWorldTransform(id) : glm::mat4(1.0f));
            }
            transform_cache_valid_.store(true, std::memory_order_release);
            return;
        }
        if (consolidated_ && !consolidated_node_slots_.empty()) {
            cached_transforms_.reserve(consolidated_node_slots_.size());
            for (const auto& slot : consolidated_node_slots_) {
                cached_transforms_.push_back(slot.id != NULL_NODE && getNodeById(slot.id)
                                                 ? getWorldTransform(slot.id)
                                                 : glm::mat4(1.0f));
            }
            transform_cache_valid_.store(true, std::memory_order_release);
            return;
        }

        for (const auto& node : nodes_) {
            if (effectiveModel(*node) && isNodeEffectivelyVisible(node->id)) {
                cached_transforms_.push_back(getWorldTransform(node->id));
            }
        }
        transform_cache_valid_.store(true, std::memory_order_release);
    }

    void Scene::rebuildCacheIfNeeded() const {
        getCombinedModel();
        rebuildTransformCacheIfNeeded();
    }

    std::vector<glm::mat4> Scene::getVisibleNodeTransforms() const {
        rebuildTransformCacheIfNeeded();
        return cached_transforms_;
    }

    std::vector<int> Scene::getVisibleNodeActiveShDegrees() const {
        std::vector<int> degrees;
        // Same slot ordering as getVisibleNodeTransforms, including retained
        // holes after consolidation. Never truncate inactive source SH data.
        if (const auto slot_ids = retainedModelSlotIds(); !slot_ids.empty()) {
            degrees.reserve(slot_ids.size());
            for (const NodeId id : slot_ids) {
                const auto* node = getNodeById(id);
                const auto* model = node ? effectiveModel(*node) : nullptr;
                degrees.push_back(model ? model->get_active_sh_degree() : 0);
            }
        } else if (consolidated_ && !consolidated_node_slots_.empty()) {
            const int fallback = cached_combined_ ? cached_combined_->get_active_sh_degree() : 0;
            degrees.reserve(consolidated_node_slots_.size());
            for (const auto& slot : consolidated_node_slots_) {
                degrees.push_back(slot.active_sh_degree >= 0 ? slot.active_sh_degree : fallback);
            }
        } else {
            for (const auto& node : nodes_) {
                const auto* model = effectiveModel(*node);
                if (model && isNodeEffectivelyVisible(node->id)) {
                    degrees.push_back(model->get_active_sh_degree());
                }
            }
        }
        return degrees;
    }

    std::vector<uint8_t> Scene::getVisibleNodeAntialiased() const {
        std::vector<uint8_t> flags;
        // Same slot ordering as getVisibleNodeTransforms / getVisibleNodeActiveShDegrees.
        if (const auto slot_ids = retainedModelSlotIds(); !slot_ids.empty()) {
            flags.reserve(slot_ids.size());
            for (const NodeId id : slot_ids) {
                const auto* node = getNodeById(id);
                flags.push_back(node && node->model && node->model->is_antialiased() ? 1u : 0u);
            }
        } else if (consolidated_ && !consolidated_node_slots_.empty()) {
            flags.reserve(consolidated_node_slots_.size());
            for (const auto& slot : consolidated_node_slots_) {
                flags.push_back(slot.antialiased ? 1u : 0u);
            }
        } else {
            for (const auto& node : nodes_) {
                if (node->model && isNodeEffectivelyVisible(node->id)) {
                    flags.push_back(node->model->is_antialiased() ? 1u : 0u);
                }
            }
        }
        return flags;
    }

    std::shared_ptr<lfs::core::Tensor> Scene::getTransformIndices() const {
        getCombinedModel();
        if (!cached_transform_indices_ && single_node_model_) {
            const size_t n = static_cast<size_t>(single_node_model_->size());
            cached_transform_indices_ = std::make_shared<lfs::core::Tensor>(
                lfs::core::Tensor::zeros({n}, lfs::core::Device::GPU, lfs::core::DataType::Int32));
        }
        rebuildTransformCacheIfNeeded();
        return cached_transform_indices_;
    }

    std::shared_ptr<lfs::core::Tensor> Scene::getVisibleSelectionIndices() const {
        getCombinedModel();
        if (!cached_visible_selection_indices_ && single_node_model_ &&
            single_node_full_selection_count_ != static_cast<size_t>(single_node_model_->size())) {
            const size_t n = static_cast<size_t>(single_node_model_->size());
            std::vector<int> visible_indices(n);
            for (size_t i = 0; i < n; ++i) {
                visible_indices[i] = static_cast<int>(single_node_selection_offset_ + i);
            }
            cached_visible_selection_indices_ = std::make_shared<lfs::core::Tensor>(
                lfs::core::Tensor::from_vector(visible_indices, {n}, lfs::core::Device::CPU).gpu());
        }
        return cached_visible_selection_indices_;
    }

    std::shared_ptr<lfs::core::Tensor> Scene::getVisibleSelectionMask() const {
        const auto selection = getSelectionMask();
        if (!selection || !selection->is_valid()) {
            return nullptr;
        }

        const auto* model = getCombinedModel();
        if (!model || static_cast<size_t>(model->size()) == selection->numel()) {
            return selection;
        }

        const auto visible_indices = getVisibleSelectionIndices();
        if (!visible_indices || !visible_indices->is_valid() ||
            visible_indices->numel() != static_cast<size_t>(model->size())) {
            return nullptr;
        }

        const auto selection_generation = selection_generation_;
        const auto visibility_generation = render_generation_.load(std::memory_order_acquire);
        if (cached_visible_selection_mask_ &&
            cached_visible_selection_mask_source_ == selection.get() &&
            cached_visible_selection_mask_model_ == model &&
            cached_visible_selection_mask_indices_ == visible_indices.get() &&
            cached_visible_selection_mask_selection_generation_ == selection_generation &&
            cached_visible_selection_mask_visibility_generation_ == visibility_generation)
            return cached_visible_selection_mask_;

        // Visible indices are built on the CUDA selection device. A restored
        // chapter mask can still be on the host. Tensor::to clones when the
        // device already matches, so transfer only a mismatch.
        Tensor selection_on_device;
        const Tensor* selection_tensor = selection.get();
        if (selection->device() != Device::CUDA) {
            selection_on_device = selection->to(Device::CUDA);
            selection_tensor = &selection_on_device;
        }
        Tensor indices_on_device;
        const Tensor* index_tensor = visible_indices.get();
        if (visible_indices->device() != selection_tensor->device()) {
            indices_on_device = visible_indices->to(selection_tensor->device());
            index_tensor = &indices_on_device;
        }
        cached_visible_selection_mask_ = std::make_shared<lfs::core::Tensor>(
            selection_tensor->index_select(0, *index_tensor).contiguous());
        cached_visible_selection_mask_source_ = selection.get();
        cached_visible_selection_mask_model_ = model;
        cached_visible_selection_mask_indices_ = visible_indices.get();
        cached_visible_selection_mask_selection_generation_ = selection_generation;
        cached_visible_selection_mask_visibility_generation_ = visibility_generation;
        return cached_visible_selection_mask_;
    }

    int Scene::getVisibleNodeIndex(const std::string& name) const {
        if (const auto slot_ids = (model_cache_valid_.load(std::memory_order_acquire) ? retainedModelSlotIds() : std::span<const NodeId>{}); !slot_ids.empty()) {
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                const auto* node = getNodeById(slot_ids[i]);
                if (node && node->name == name && isNodeEffectivelyVisible(node->id))
                    return static_cast<int>(i);
            }
            return -1;
        }

        if (consolidated_ && !consolidated_node_slots_.empty()) {
            for (size_t index = 0; index < consolidated_node_slots_.size(); ++index) {
                const auto& slot = consolidated_node_slots_[index];
                const auto* node = slot.id == NULL_NODE ? nullptr : getNodeById(slot.id);
                if (node && node->name == name && isNodeEffectivelyVisible(node->id)) {
                    return static_cast<int>(index);
                }
            }
            return -1;
        }

        int index = 0;
        for (const auto& node : nodes_) {
            if (!effectiveModel(*node) || !isNodeEffectivelyVisible(node->id))
                continue;
            if (node->name == name)
                return index;
            ++index;
        }
        return -1;
    }

    int Scene::getVisibleNodeIndex(const NodeId node_id) const {
        if (node_id == NULL_NODE)
            return -1;

        if (const auto slot_ids = (model_cache_valid_.load(std::memory_order_acquire) ? retainedModelSlotIds() : std::span<const NodeId>{}); !slot_ids.empty()) {
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                const auto* node = getNodeById(slot_ids[i]);
                if (node && node->id == node_id && isNodeEffectivelyVisible(node->id))
                    return static_cast<int>(i);
            }
            return -1;
        }

        if (consolidated_ && !consolidated_node_slots_.empty()) {
            for (size_t index = 0; index < consolidated_node_slots_.size(); ++index) {
                const auto& slot = consolidated_node_slots_[index];
                const auto* node = slot.id == NULL_NODE ? nullptr : getNodeById(slot.id);
                if (node && node->id == node_id && isNodeEffectivelyVisible(node->id)) {
                    return static_cast<int>(index);
                }
            }
            return -1;
        }

        int index = 0;
        for (const auto& node : nodes_) {
            if (!effectiveModel(*node) || !isNodeEffectivelyVisible(node->id))
                continue;
            if (node->id == node_id)
                return index;
            ++index;
        }
        return -1;
    }

    std::vector<bool> Scene::getSelectedNodeMask(const std::vector<std::string>& selected_node_names) const {
        const auto slot_ids = (model_cache_valid_.load(std::memory_order_acquire) ? retainedModelSlotIds() : std::span<const NodeId>{});
        const auto consolidated_visible_count = [&]() -> std::optional<size_t> {
            if (consolidated_ && !consolidated_node_slots_.empty()) {
                return consolidated_node_slots_.size();
            }
            return std::nullopt;
        }();
        const size_t visible_count = [&] {
            if (!slot_ids.empty())
                return slot_ids.size();
            if (consolidated_visible_count)
                return *consolidated_visible_count;
            return static_cast<size_t>(std::count_if(nodes_.begin(), nodes_.end(), [this](const auto& n) {
                return effectiveModel(*n) && isNodeEffectivelyVisible(n->id);
            }));
        }();
        const size_t mask_count = consolidated_visible_count.value_or(visible_count);

        if (selected_node_names.empty()) {
            return std::vector<bool>(mask_count, false);
        }

        std::set<NodeId> selected_ids;
        for (const auto& name : selected_node_names) {
            const SceneNode* selected = getNode(name);
            if (!selected)
                continue;

            if (selected->type == NodeType::CROPBOX && selected->parent_id != NULL_NODE) {
                selected = getNodeById(selected->parent_id);
                if (!selected)
                    continue;
            }
            selected_ids.insert(selected->id);
        }

        if (selected_ids.empty()) {
            return std::vector<bool>(mask_count, false);
        }

        const auto isSelectedOrDescendant = [this, &selected_ids](const SceneNode* node) {
            for (const SceneNode* n = node; n; n = (n->parent_id != NULL_NODE) ? getNodeById(n->parent_id) : nullptr) {
                if (selected_ids.count(n->id) > 0)
                    return true;
            }
            return false;
        };

        if (!slot_ids.empty()) {
            std::vector<bool> mask(slot_ids.size(), false);
            for (size_t i = 0; i < slot_ids.size(); ++i) {
                const auto* node = getNodeById(slot_ids[i]);
                mask[i] = node && isSelectedOrDescendant(node);
            }
            return mask;
        }

        if (consolidated_visible_count) {
            std::vector<bool> mask(consolidated_node_slots_.size(), false);
            for (size_t slot_index = 0; slot_index < consolidated_node_slots_.size(); ++slot_index) {
                const auto& slot = consolidated_node_slots_[slot_index];
                const auto* node = slot.id == NULL_NODE ? nullptr : getNodeById(slot.id);
                mask[slot_index] = node && isSelectedOrDescendant(node);
            }
            return mask;
        }

        std::vector<bool> mask;
        mask.reserve(visible_count);
        for (const auto& node : nodes_) {
            if (effectiveModel(*node) && isNodeEffectivelyVisible(node->id)) {
                mask.push_back(isSelectedOrDescendant(node.get()));
            }
        }
        return mask;
    }

    std::shared_ptr<lfs::core::Tensor> Scene::getSelectionMask() const {
        return getSelectionMask(SelectionDomain::Splat);
    }

    size_t Scene::selectedCount() const {
        const size_t splat_capacity = currentSelectionCapacity(SelectionDomain::Splat);
        const size_t point_cloud_capacity = currentSelectionCapacity(SelectionDomain::PointCloud);
        std::unique_lock lock(selection_mutex_);

        const auto matches_capacity = [](const std::shared_ptr<Tensor>& mask, const size_t capacity) {
            return !mask || (mask->is_valid() && mask->ndim() == 1 && mask->numel() == capacity);
        };
        if (!matches_capacity(selection_mask_, splat_capacity) ||
            !matches_capacity(point_cloud_selection_mask_, point_cloud_capacity)) {
            selected_count_valid_ = false;
        }

        if (!selected_count_valid_) {
            const auto count_selected = [](const Tensor& mask) {
#if defined(_WIN32) && defined(LFS_BUILD_CUDA_PTX_ONLY)
                if (mask.device() == Device::CUDA)
                    return mask.to_pageable_host().count_nonzero();
#endif
                return mask.count_nonzero();
            };
            selected_count_ = 0;
            if (selection_mask_ && selection_mask_->is_valid() && selection_mask_->ndim() == 1 &&
                selection_mask_->numel() == splat_capacity) {
                selected_count_ += count_selected(*selection_mask_);
            }
            if (point_cloud_selection_mask_ && point_cloud_selection_mask_->is_valid() &&
                point_cloud_selection_mask_->ndim() == 1 &&
                point_cloud_selection_mask_->numel() == point_cloud_capacity) {
                selected_count_ += count_selected(*point_cloud_selection_mask_);
            }
            selected_count_valid_ = true;
        }
        return selected_count_;
    }

    std::shared_ptr<lfs::core::Tensor> Scene::getSelectionMask(
        const SelectionDomain domain) const {
        const size_t expected_size =
            currentSelectionCapacity(domain);
        std::shared_lock lock(selection_mutex_);
        const auto& domain_mask =
            domain == SelectionDomain::Splat
                ? selection_mask_
                : point_cloud_selection_mask_;
        const bool domain_has_selection =
            domain == SelectionDomain::Splat
                ? has_selection_
                : has_point_cloud_selection_;
        if (!domain_has_selection) {
            return nullptr;
        }
        if (!domain_mask || !domain_mask->is_valid() ||
            domain_mask->numel() != expected_size) {
            return nullptr;
        }
        return domain_mask;
    }

    void Scene::setSelection(const std::vector<size_t>& selected_indices) {
        const size_t total = currentSelectionCapacity();
        if (total == 0) {
            clearSelection();
            return;
        }

        auto mask_cpu = lfs::core::Tensor::zeros({total}, lfs::core::Device::CPU, lfs::core::DataType::UInt8);
        uint8_t* mask_data = mask_cpu.ptr<uint8_t>();
        for (const size_t idx : selected_indices) {
            if (idx < total) {
                mask_data[idx] = 1;
            }
        }

        size_t selected_count = 0;
        auto normalized = normalizeSelectionMask(
            std::make_shared<lfs::core::Tensor>(mask_cpu.gpu()),
            total,
            &selected_count);

        bool has_selection = false;
        {
            std::unique_lock lock(selection_mutex_);
            selection_mask_ = std::move(normalized);
            // Match setSelectionMask: empty index lists must clear selection so a
            // size-matched all-zero mask cannot keep has_selection_ stuck true.
            const bool valid =
                selection_mask_ && selection_mask_->is_valid() && selection_mask_->numel() > 0;
            has_selection_ = valid && selected_count > 0;
            has_selection = has_selection_;
            if (!has_selection_) {
                selection_mask_.reset();
                selected_count = 0;
            }
            selected_count_ = selected_count;
            selected_count_valid_ = true;
            selection_group_counts_dirty_ = true;
        }
        events::state::SelectionChanged{
            .has_selection = has_selection,
            .count = static_cast<int>(std::min(selected_count, static_cast<size_t>(std::numeric_limits<int>::max())))}
            .emit();
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    void Scene::setSelectionMask(std::shared_ptr<lfs::core::Tensor> mask) {
        size_t count = 0;
        bool has_selection = false;
        const size_t expected_size = currentSelectionCapacity();
        mask = normalizeSelectionMask(std::move(mask), expected_size, &count);
        {
            std::unique_lock lock(selection_mutex_);
            selection_mask_ = std::move(mask);
            const bool valid =
                selection_mask_ && selection_mask_->is_valid() && selection_mask_->numel() > 0;

            // Treat an all-zero tensor as "no selection" to keep API semantics consistent.
            has_selection_ = valid && count > 0;
            has_selection = has_selection_;
            if (!has_selection_) {
                selection_mask_.reset();
                count = 0;
            }
            selected_count_ = count;
            selected_count_valid_ = true;
            selection_group_counts_dirty_ = true;
        }
        events::state::SelectionChanged{
            .has_selection = has_selection,
            .count = static_cast<int>(std::min(count, static_cast<size_t>(std::numeric_limits<int>::max())))}
            .emit();
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    void Scene::setSelectionMask(
        const SelectionDomain domain,
        std::shared_ptr<lfs::core::Tensor> mask) {
        if (domain == SelectionDomain::Splat) {
            setSelectionMask(std::move(mask));
            return;
        }

        const size_t expected_size =
            currentSelectionCapacity(domain);
        size_t count = 0;
        if (mask && mask->is_valid() && mask->numel() != 0) {
            if (mask->numel() != expected_size) {
                LOG_WARN(
                    "Ignoring point-cloud selection mask with stale size: "
                    "scene has {}, mask has {}",
                    expected_size,
                    mask->numel());
                mask.reset();
            } else {
                if (mask->ndim() != 1) {
                    mask = std::make_shared<Tensor>(
                        mask->reshape(
                            TensorShape{mask->numel()}));
                }
                if (mask->dtype() != DataType::UInt8) {
                    mask = std::make_shared<Tensor>(
                        mask->to(DataType::UInt8));
                }
                count = mask->count_nonzero();
                if (count == 0) {
                    mask.reset();
                }
            }
        } else {
            mask.reset();
        }

        {
            std::unique_lock lock(selection_mutex_);
            point_cloud_selection_mask_ = std::move(mask);
            has_point_cloud_selection_ =
                point_cloud_selection_mask_ != nullptr;
            selected_count_valid_ = false;
            selection_group_counts_dirty_ = true;
        }
        const int selection_count = static_cast<int>(
            std::min(
                count,
                static_cast<size_t>(
                    std::numeric_limits<int>::max())));
        events::state::SelectionChanged{
            .has_selection = count > 0,
            .count = selection_count}
            .emit();
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    void Scene::setSelectionMaskDeferred(std::shared_ptr<lfs::core::Tensor> mask,
                                         const bool has_selection,
                                         const size_t selected_count_hint) {
        const size_t expected_size = currentSelectionCapacity();
        mask = normalizeSelectionMask(std::move(mask), expected_size, nullptr);
        bool installed = false;
        {
            std::unique_lock lock(selection_mutex_);
            selection_mask_ = (has_selection && mask && mask->is_valid())
                                  ? std::move(mask)
                                  : nullptr;
            has_selection_ = selection_mask_ != nullptr && has_selection;
            installed = has_selection_;
            selected_count_ = has_selection_ ? selected_count_hint : 0;
            selected_count_valid_ = !has_selection_;
            selection_group_counts_dirty_ = has_selection_;
        }
        events::state::SelectionChanged{
            .has_selection = installed,
            .count = static_cast<int>(std::min(
                selected_count_, static_cast<size_t>(std::numeric_limits<int>::max())))}
            .emit();
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    void Scene::applyDeferredSelectionCounts(
        const size_t selected_count,
        const SelectionGroupCounts& group_counts) {
        bool was_selected = false;
        bool has_selection = false;
        {
            std::unique_lock lock(selection_mutex_);
            was_selected = has_selection_;
            selected_count_ = selected_count;
            has_selection_ = selected_count > 0 && selection_mask_ &&
                             selection_mask_->is_valid();
            has_selection = has_selection_;
            if (!has_selection_) {
                selection_mask_.reset();
                selected_count_ = 0;
            }
            selected_count_valid_ = true;
        }
        if (has_selection) {
            applySelectionGroupCounts(group_counts);
        } else {
            clearSelectionGroupCounts();
        }
        selection_group_counts_dirty_ = false;
        if (was_selected != has_selection || was_selected) {
            events::state::SelectionChanged{
                .has_selection = has_selection,
                .count = static_cast<int>(std::min(
                    selected_count_, static_cast<size_t>(std::numeric_limits<int>::max())))}
                .emit();
            notifyMutation(MutationType::SELECTION_CHANGED);
        }
    }

    void Scene::clearSelection() {
        {
            std::unique_lock lock(selection_mutex_);
            selection_mask_.reset();
            point_cloud_selection_mask_.reset();
            has_selection_ = false;
            has_point_cloud_selection_ = false;
            selected_count_ = 0;
            selected_count_valid_ = true;
        }
        clearSelectionGroupCounts();
        selection_group_counts_dirty_ = false;
        events::state::SelectionChanged{.has_selection = false, .count = 0}.emit();
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    bool Scene::hasSelection() const {
        return getSelectionMask() != nullptr;
    }

    Scene::SelectionStateMetadata Scene::captureSelectionStateMetadata() const {
        SelectionStateMetadata metadata;
        metadata.has_selection = hasSelection();
        metadata.groups = selection_groups_;
        metadata.active_group_id = active_selection_group_;
        metadata.next_group_id = next_group_id_;
        return metadata;
    }

    Scene::SelectionStateSnapshot Scene::captureSelectionState() const {
        SelectionStateSnapshot snapshot;
        if (const auto mask = getSelectionMask(); mask && mask->is_valid()) {
            snapshot.has_selection = true;
            snapshot.mask = std::make_shared<lfs::core::Tensor>(mask->clone());
        }
        const auto metadata = captureSelectionStateMetadata();
        snapshot.groups = metadata.groups;
        snapshot.active_group_id = metadata.active_group_id;
        snapshot.next_group_id = metadata.next_group_id;
        snapshot.has_selection = metadata.has_selection;
        return snapshot;
    }

    void Scene::restoreSelectionState(const SelectionStateSnapshot& snapshot) {
        int count = 0;
        const size_t expected_size = currentSelectionCapacity();
        const bool has_selection =
            snapshot.has_selection && snapshot.mask && snapshot.mask->is_valid() &&
            snapshot.mask->numel() > 0 && snapshot.mask->numel() == expected_size;
        if (snapshot.has_selection && snapshot.mask && snapshot.mask->is_valid() &&
            snapshot.mask->numel() > 0 && snapshot.mask->numel() != expected_size) {
            LOG_WARN("Ignoring restored selection_mask with stale size: scene has {}, mask has {}",
                     expected_size, snapshot.mask->numel());
        }

        {
            std::unique_lock lock(selection_mutex_);
            selection_mask_ = has_selection
                                  ? std::make_shared<lfs::core::Tensor>(snapshot.mask->clone())
                                  : nullptr;
            has_selection_ = has_selection;
            selected_count_ = 0;
            selected_count_valid_ = true;
            selection_group_counts_dirty_ = false;
            if (has_selection_) {
                selected_count_ = selection_mask_->count_nonzero();
                count = static_cast<int>(std::min(
                    selected_count_, static_cast<size_t>(std::numeric_limits<int>::max())));
            }
        }

        selection_groups_ = snapshot.groups;
        active_selection_group_ = snapshot.active_group_id;
        next_group_id_ = snapshot.next_group_id;
        if (next_group_id_ == 0 &&
            selection_groups_.size() != 255) {
            std::array<bool, 256> used{};
            for (const auto& group : selection_groups_) {
                used[group.id] = true;
            }
            for (std::uint16_t candidate = 1;
                 candidate <= 255;
                 ++candidate) {
                if (!used[candidate]) {
                    next_group_id_ =
                        static_cast<std::uint8_t>(candidate);
                    break;
                }
            }
        }

        events::state::SelectionChanged{.has_selection = has_selection_, .count = count}.emit();
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    bool Scene::renameNode(const NodeId id, const std::string& new_name) {
        if (const auto* node = getNodeById(id); node && node->isExternalPreview())
            return false;
        if (id == NULL_NODE) {
            return false;
        }

        auto* node = getNodeById(id);
        if (!node) {
            LOG_WARN("Scene: Cannot find node id {} to rename", id);
            return false;
        }

        if (new_name.empty()) {
            LOG_WARN("Cannot rename node '{}' to empty name", node->name);
            return false;
        }

        if (node->name == new_name)
            return true;

        if (name_to_id_.contains(new_name)) {
            LOG_WARN("Cannot rename '{}' to '{}' - name exists", node->name, new_name);
            return false;
        }

        const std::string old_name = node->name;
        assert(!old_name.empty());
        const auto old_name_it = name_to_id_.find(old_name);
        if (old_name_it != name_to_id_.end() &&
            old_name_it->second == id) {
            name_to_id_.erase(old_name_it);
            const auto replacement = std::ranges::find_if(
                nodes_,
                [&](const std::unique_ptr<SceneNode>& candidate) {
                    return candidate->id != id &&
                           candidate->name == old_name;
                });
            if (replacement != nodes_.end()) {
                name_to_id_.emplace(old_name, (*replacement)->id);
            }
        }
        name_to_id_[new_name] = id;
        node->name = new_name;

        if (training_model_uuid_ == node->uuid)
            training_model_node_ = new_name;

        notifyMutation(MutationType::NODE_RENAMED);
        LOG_DEBUG("Renamed node '{}' to '{}'", old_name, new_name);
        return true;
    }

    bool Scene::renameNode(std::string old_name, const std::string& new_name) {
        if (old_name.empty())
            return false;

        auto it = name_to_id_.find(old_name);
        if (it == name_to_id_.end()) {
            LOG_WARN("Scene: Cannot find node '{}' to rename", old_name);
            return false;
        }

        return renameNode(it->second, new_name);
    }

    void Scene::markPayloadDiverged(const NodeId id) {
        if (auto* node = getNodeById(id)) {
            node->payload_diverged = true;
        }
    }

    void Scene::setConsolidatedAntialiased(const bool antialiased) {
        bool mutated = false;
        {
            std::lock_guard<std::mutex> lock(combined_model_mutex_);
            if (!consolidated_ || !cached_combined_) {
                return;
            }
            for (auto& slot : consolidated_node_slots_) {
                if (slot.id != NULL_NODE && slot.antialiased != antialiased) {
                    slot.antialiased = antialiased;
                    markPayloadDiverged(slot.id);
                    mutated = true;
                }
            }
            if (mutated) {
                cached_combined_->set_antialiased(antialiased);
                ++consolidated_generation_;
            }
        }
        if (mutated) {
            notifyMutation(MutationType::MODEL_CHANGED);
        }
    }

    size_t Scene::applyDeleted() {
        // SplatData::apply_deleted() restores one model when its own gather
        // fails. Validate every model first as well, so a later invalid mask
        // cannot leave earlier models compacted.
        for (const auto& node : nodes_) {
            if (!node->model || !node->model->has_deleted_mask())
                continue;

            const auto& model = *node->model;
            const auto& mask = model.deleted();
            const auto& means = model.means_raw();
            const auto& sh0 = model.sh0();
            const auto& scaling = model.scaling_raw();
            const auto& rotation = model.rotation_raw();
            const auto& opacity = model.opacity_raw();
            const auto& shN = model.shN();
            if (!means.is_valid() || means.ndim() == 0) {
                LOG_ERROR("applyDeleted: invalid means for node '{}', aborting", node->name);
                return 0;
            }
            const size_t model_size = static_cast<size_t>(model.size());
            if (!sh0.is_valid() || sh0.ndim() == 0 || !scaling.is_valid() || scaling.ndim() == 0 ||
                !rotation.is_valid() || rotation.ndim() == 0 || !opacity.is_valid() || opacity.ndim() == 0 ||
                mask.ndim() != 1 ||
                static_cast<size_t>(mask.numel()) != model_size ||
                mask.dtype() != DataType::Bool ||
                mask.device() != means.device() || sh0.size(0) != model_size ||
                scaling.size(0) != model_size || rotation.size(0) != model_size ||
                opacity.size(0) != model_size ||
                (shN.is_valid() && shN.device() != means.device())) {
                LOG_ERROR("applyDeleted: invalid deletion state for node '{}', aborting", node->name);
                return 0;
            }

            try {
                const auto keep_mask = mask.logical_not();
                if (keep_mask.count_nonzero() == 0) {
                    LOG_WARN("applyDeleted: node '{}' would lose all gaussians, aborting", node->name);
                    return 0;
                }
            } catch (const std::exception& error) {
                LOG_ERROR("applyDeleted: cannot validate node '{}': {}, aborting", node->name, error.what());
                return 0;
            } catch (...) {
                LOG_ERROR("applyDeleted: cannot validate node '{}', aborting", node->name);
                return 0;
            }
        }

        size_t total_removed = 0;

        for (auto& node : nodes_) {
            if (node->model && node->model->has_deleted_mask()) {
                const size_t removed = node->model->apply_deleted();
                if (removed > 0) {
                    node->gaussian_count.store(node->model->size(), std::memory_order_release);
                    node->centroid = computeCentroid(node->model.get());
                    markPayloadDiverged(node->id);
                    total_removed += removed;
                }
            }
        }

        if (total_removed > 0) {
            Transaction txn(*this);
            clearSelection();
            notifyMutation(MutationType::MODEL_CHANGED);
        }

        return total_removed;
    }

    static constexpr std::array<glm::vec3, 8> GROUP_COLOR_PALETTE = {{
        {1.0f, 0.3f, 0.3f}, // Red
        {0.3f, 1.0f, 0.3f}, // Green
        {0.3f, 0.5f, 1.0f}, // Blue
        {1.0f, 1.0f, 0.3f}, // Yellow
        {1.0f, 0.5f, 0.0f}, // Orange
        {0.8f, 0.3f, 1.0f}, // Purple
        {0.3f, 1.0f, 1.0f}, // Cyan
        {1.0f, 0.5f, 0.8f}, // Pink
    }};

    SelectionGroup* Scene::findGroup(const uint8_t id) {
        const auto it = std::find_if(selection_groups_.begin(), selection_groups_.end(),
                                     [id](const SelectionGroup& g) { return g.id == id; });
        return (it != selection_groups_.end()) ? &(*it) : nullptr;
    }

    const SelectionGroup* Scene::findGroup(const uint8_t id) const {
        const auto it = std::find_if(selection_groups_.begin(), selection_groups_.end(),
                                     [id](const SelectionGroup& g) { return g.id == id; });
        return (it != selection_groups_.end()) ? &(*it) : nullptr;
    }

    void Scene::applySelectionGroupCounts(const SelectionGroupCounts& group_counts) {
        for (auto& group : selection_groups_) {
            group.count = group_counts[group.id];
        }
    }

    void Scene::clearSelectionGroupCounts() {
        for (auto& group : selection_groups_) {
            group.count = 0;
        }
    }

    uint8_t Scene::addSelectionGroup(const std::string& name, const glm::vec3& color) {
        if (next_group_id_ == 0) {
            LOG_WARN("Maximum selection groups reached");
            return 0;
        }

        SelectionGroup group;
        group.id = next_group_id_++;
        group.name = name.empty() ? "Group " + std::to_string(group.id) : name;
        group.color = (color == glm::vec3(0.0f))
                          ? GROUP_COLOR_PALETTE[(group.id - 1) % GROUP_COLOR_PALETTE.size()]
                          : color;
        group.count = 0;

        selection_groups_.push_back(group);
        active_selection_group_ = group.id;

        notifyMutation(MutationType::SELECTION_CHANGED);
        LOG_DEBUG("Added selection group '{}' (ID {})", group.name, group.id);
        return group.id;
    }

    void Scene::removeSelectionGroup(const uint8_t id) {
        Transaction txn(*this);

        const auto it = std::find_if(selection_groups_.begin(), selection_groups_.end(),
                                     [id](const SelectionGroup& g) { return g.id == id; });
        if (it == selection_groups_.end())
            return;

        clearSelectionGroup(id);
        const std::string name = it->name;
        selection_groups_.erase(it);

        if (selection_groups_.empty()) {
            next_group_id_ = 1;
            addSelectionGroup("Group 1", glm::vec3(0.0f));
        } else if (active_selection_group_ == id) {
            active_selection_group_ = selection_groups_.back().id;
        }

        notifyMutation(MutationType::SELECTION_CHANGED);
        LOG_DEBUG("Removed selection group '{}' (ID {})", name, id);
    }

    void Scene::renameSelectionGroup(const uint8_t id, const std::string& name) {
        if (auto* group = findGroup(id)) {
            group->name = name;
            notifyMutation(MutationType::SELECTION_CHANGED);
        }
    }

    void Scene::setSelectionGroupColor(const uint8_t id, const glm::vec3& color) {
        if (auto* group = findGroup(id)) {
            group->color = color;
            notifyMutation(MutationType::SELECTION_CHANGED);
        }
    }

    void Scene::setSelectionGroupLocked(const uint8_t id, const bool locked) {
        if (auto* group = findGroup(id)) {
            group->locked = locked;
            notifyMutation(MutationType::SELECTION_CHANGED);
        }
    }

    bool Scene::isSelectionGroupLocked(const uint8_t id) const {
        const auto* group = findGroup(id);
        return group ? group->locked : false;
    }

    const SelectionGroup* Scene::getSelectionGroup(const uint8_t id) const {
        return findGroup(id);
    }

    void Scene::setActiveSelectionGroup(const uint8_t id) {
        if (active_selection_group_ == id)
            return;
        if (id != 0 && !findGroup(id))
            return;
        active_selection_group_ = id;
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    void Scene::updateSelectionGroupCounts() {
        if (!selection_group_counts_dirty_) {
            return;
        }
        clearSelectionGroupCounts();

        std::array<std::shared_ptr<lfs::core::Tensor>, 2>
            selection_masks;
        bool has_valid_mask = false;
        {
            std::shared_lock lock(selection_mutex_);
            selection_masks = {
                selection_mask_,
                point_cloud_selection_mask_,
            };
            has_valid_mask = std::ranges::any_of(
                selection_masks,
                [](const auto& mask) { return mask && mask->is_valid(); });
        }
        if (!has_valid_mask) {
            {
                std::unique_lock lock(selection_mutex_);
                selected_count_ = 0;
                selected_count_valid_ = true;
            }
            selection_group_counts_dirty_ = false;
            return;
        }

        for (const auto& selection_mask : selection_masks) {
            if (!selection_mask || !selection_mask->is_valid()) {
                continue;
            }
            const auto mask_cpu =
                selection_mask->cpu().to(DataType::UInt8).contiguous();
            const uint8_t* data = mask_cpu.ptr<uint8_t>();
            const size_t n = mask_cpu.numel();

            for (size_t i = 0; i < n; ++i) {
                const uint8_t group_id = data[i];
                if (auto* group = findGroup(group_id)) {
                    group->count++;
                }
            }
        }
        size_t selected_count = 0;
        for (const auto& group : selection_groups_) {
            selected_count += group.count;
        }
        {
            std::unique_lock lock(selection_mutex_);
            selected_count_ = selected_count;
            selected_count_valid_ = true;
        }
        selection_group_counts_dirty_ = false;
    }

    void Scene::clearSelectionGroup(const uint8_t id) {
        std::array<std::shared_ptr<lfs::core::Tensor>, 2>
            selection_masks;
        {
            std::shared_lock lock(selection_mutex_);
            selection_masks = {
                selection_mask_,
                point_cloud_selection_mask_,
            };
            if (std::ranges::none_of(
                    selection_masks,
                    [](const auto& mask) {
                        return mask && mask->is_valid();
                    })) {
                return;
            }
        }

        std::array<bool, 2> any_remaining{};
        for (std::size_t domain_index = 0;
             domain_index < selection_masks.size();
             ++domain_index) {
            const auto& selection_mask =
                selection_masks[domain_index];
            if (!selection_mask || !selection_mask->is_valid()) {
                continue;
            }
            auto mask_cpu =
                selection_mask->cpu().to(DataType::UInt8).contiguous();
            uint8_t* data = mask_cpu.ptr<uint8_t>();
            const size_t n = mask_cpu.numel();

            for (size_t i = 0; i < n; ++i) {
                if (data[i] == id) {
                    data[i] = 0;
                } else if (data[i] > 0) {
                    any_remaining[domain_index] = true;
                }
            }
            *selection_mask = mask_cpu.to(selection_mask->device());
        }

        {
            std::unique_lock lock(selection_mutex_);
            has_selection_ =
                selection_mask_ && selection_mask_->is_valid() &&
                any_remaining[0];
            has_point_cloud_selection_ =
                point_cloud_selection_mask_ &&
                point_cloud_selection_mask_->is_valid() &&
                any_remaining[1];
            selected_count_valid_ = false;
        }

        if (auto* group = findGroup(id)) {
            group->count = 0;
        }
        selection_group_counts_dirty_ = true;
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    void Scene::clearUnlockedSelection() {
        std::vector<uint8_t> locked_ids;
        for (const auto& group : selection_groups_) {
            if (group.locked)
                locked_ids.push_back(group.id);
        }
        if (locked_ids.empty()) {
            clearSelection();
            return;
        }

        std::array<std::shared_ptr<lfs::core::Tensor>, 2>
            selection_masks;
        {
            std::shared_lock lock(selection_mutex_);
            selection_masks = {
                selection_mask_,
                point_cloud_selection_mask_,
            };
        }

        std::array<std::shared_ptr<lfs::core::Tensor>, 2> kept_masks;
        std::array<size_t, 2> kept_counts{};
        for (std::size_t domain_index = 0;
             domain_index < selection_masks.size();
             ++domain_index) {
            const auto& selection_mask =
                selection_masks[domain_index];
            if (!selection_mask || !selection_mask->is_valid()) {
                continue;
            }
            const auto values = selection_mask->to(DataType::UInt8);
            auto keep = values.eq(static_cast<float>(locked_ids.front()));
            for (std::size_t i = 1; i < locked_ids.size(); ++i) {
                keep = keep.logical_or(values.eq(static_cast<float>(locked_ids[i])));
            }
            kept_counts[domain_index] = keep.count_nonzero();
            kept_masks[domain_index] =
                std::make_shared<lfs::core::Tensor>(values.where(keep, Tensor::zeros_like(values)));
        }

        const size_t kept_count = kept_counts[0] + kept_counts[1];
        if (kept_count == 0) {
            clearSelection();
            return;
        }

        {
            std::unique_lock lock(selection_mutex_);
            if (kept_masks[0])
                selection_mask_ = kept_masks[0];
            if (kept_masks[1])
                point_cloud_selection_mask_ = kept_masks[1];
            has_selection_ = kept_counts[0] > 0;
            has_point_cloud_selection_ = kept_counts[1] > 0;
            selected_count_ = kept_count;
            selected_count_valid_ = true;
        }

        for (auto& group : selection_groups_) {
            if (!group.locked)
                group.count = 0;
        }
        selection_group_counts_dirty_ = true;
        events::state::SelectionChanged{
            .has_selection = true,
            .count = static_cast<int>(std::min(kept_count, static_cast<size_t>(std::numeric_limits<int>::max())))}
            .emit();
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    void Scene::resetSelectionState() {
        Transaction txn(*this);
        {
            std::unique_lock lock(selection_mutex_);
            selection_mask_.reset();
            point_cloud_selection_mask_.reset();
            has_selection_ = false;
            has_point_cloud_selection_ = false;
            selected_count_ = 0;
            selected_count_valid_ = true;
        }
        selection_groups_.clear();
        next_group_id_ = 1;
        selection_group_counts_dirty_ = false;
        addSelectionGroup("Group 1", glm::vec3(0.0f));
        notifyMutation(MutationType::SELECTION_CHANGED);
    }

    NodeId Scene::addGroup(const std::string& name, const NodeId parent) {
        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::GROUP))
                return NULL_NODE;
        }
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::GROUP;
        node->name = name;

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added group node '{}' (id={})", name, id);
        return id;
    }

    NodeId Scene::addPlySequence(const std::string& name, const NodeId parent, const size_t frame_count) {
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::PLY_SEQUENCE;
        node->name = name;
        node->gaussian_count.store(frame_count, std::memory_order_release);

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added PLY sequence node '{}' (id={})", name, id);
        return id;
    }

    NodeId Scene::addSplatPlaceholder(const std::string& name, const NodeId parent) {
        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::SPLAT))
                return NULL_NODE;
        }
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::SPLAT;
        node->name = name;
        node->gaussian_count.store(0, std::memory_order_release);
        node->payload_hydration = PayloadHydrationState::Unloaded;

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added splat placeholder node '{}' (id={})", name, id);
        return id;
    }

    NodeId Scene::addSplat(const std::string& name, std::unique_ptr<lfs::core::SplatData> model, const NodeId parent, Uuid* inserted_uuid) {
        if (!model) {
            LOG_WARN("Cannot add splat node '{}': model is null", name);
            return NULL_NODE;
        }

        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::SPLAT))
                return NULL_NODE;
        }

        if (getNodeIdByName(name) != NULL_NODE) {
            LOG_WARN("Cannot add duplicate splat node '{}'", name);
            return NULL_NODE;
        }

        const size_t gaussian_count = static_cast<size_t>(model->size());
        const glm::vec3 centroid = computeCentroid(model.get());

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::SPLAT;
        node->name = name;
        node->model = std::move(model);
        node->gaussian_count.store(gaussian_count, std::memory_order_release);
        node->centroid = centroid;
        node->payload_hydration = PayloadHydrationState::Loaded;

        const NodeId id = insertNode(std::move(node), false, std::nullopt, inserted_uuid);
        if (id != NULL_NODE)
            LOG_DEBUG("Added splat node '{}' (id={}, {} gaussians)", name, id, gaussian_count);
        return id;
    }

    NodeId Scene::addPointCloud(const std::string& name, std::shared_ptr<lfs::core::PointCloud> point_cloud, const NodeId parent) {
        if (!point_cloud) {
            LOG_WARN("Cannot add point cloud node '{}': point cloud is null", name);
            return NULL_NODE;
        }
        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::POINTCLOUD))
                return NULL_NODE;
        }

        const size_t point_count = point_cloud->size();
        glm::vec3 centroid(0.0f);
        glm::vec3 pc_min(0.0f);
        glm::vec3 pc_max(0.0f);
        bool have_bounds = false;
        if (point_count > 0 && point_cloud->means.is_valid() && point_cloud->means.ndim() == 2 &&
            point_cloud->means.size(1) == 3) {
            if (point_cloud->means.device() == Device::CPU &&
                point_cloud->means.dtype() == DataType::Float32) {
                const Tensor means_contig = point_cloud->means.is_contiguous()
                                                ? point_cloud->means
                                                : point_cloud->means.contiguous();
                const float* const data = means_contig.ptr<float>();
                double sx = 0.0, sy = 0.0, sz = 0.0;
                float lo_x = std::numeric_limits<float>::max();
                float lo_y = std::numeric_limits<float>::max();
                float lo_z = std::numeric_limits<float>::max();
                float hi_x = std::numeric_limits<float>::lowest();
                float hi_y = std::numeric_limits<float>::lowest();
                float hi_z = std::numeric_limits<float>::lowest();
#pragma omp parallel reduction(+ : sx, sy, sz) if (point_count >= 65536)
                {
                    float local_lo_x = std::numeric_limits<float>::max();
                    float local_lo_y = std::numeric_limits<float>::max();
                    float local_lo_z = std::numeric_limits<float>::max();
                    float local_hi_x = std::numeric_limits<float>::lowest();
                    float local_hi_y = std::numeric_limits<float>::lowest();
                    float local_hi_z = std::numeric_limits<float>::lowest();
#pragma omp for schedule(static)
                    for (int64_t i = 0; i < static_cast<int64_t>(point_count); ++i) {
                        const float x = data[static_cast<size_t>(i) * 3 + 0];
                        const float y = data[static_cast<size_t>(i) * 3 + 1];
                        const float z = data[static_cast<size_t>(i) * 3 + 2];
                        sx += static_cast<double>(x);
                        sy += static_cast<double>(y);
                        sz += static_cast<double>(z);
                        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                            if (x < local_lo_x)
                                local_lo_x = x;
                            if (y < local_lo_y)
                                local_lo_y = y;
                            if (z < local_lo_z)
                                local_lo_z = z;
                            if (x > local_hi_x)
                                local_hi_x = x;
                            if (y > local_hi_y)
                                local_hi_y = y;
                            if (z > local_hi_z)
                                local_hi_z = z;
                        }
                    }
#pragma omp critical(lfs_point_cloud_bounds)
                    {
                        lo_x = std::min(lo_x, local_lo_x);
                        lo_y = std::min(lo_y, local_lo_y);
                        lo_z = std::min(lo_z, local_lo_z);
                        hi_x = std::max(hi_x, local_hi_x);
                        hi_y = std::max(hi_y, local_hi_y);
                        hi_z = std::max(hi_z, local_hi_z);
                    }
                }
                const double inv_n = 1.0 / static_cast<double>(point_count);
                centroid = {static_cast<float>(sx * inv_n),
                            static_cast<float>(sy * inv_n),
                            static_cast<float>(sz * inv_n)};
                if (lo_x <= hi_x) {
                    pc_min = {lo_x, lo_y, lo_z};
                    pc_max = {hi_x, hi_y, hi_z};
                    have_bounds = true;
                }
            } else {
                const auto mean_cpu = point_cloud->means.mean({0}, false).cpu();
                const float* const m = mean_cpu.ptr<float>();
                centroid = {m[0], m[1], m[2]};
                have_bounds = lfs::core::compute_bounds(*point_cloud, pc_min, pc_max, 0.0f, false);
            }
        }

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::POINTCLOUD;
        node->name = name;
        const auto* const pc_ptr = point_cloud.get();
        const void* const means_ptr = point_cloud->means.is_valid() ? point_cloud->means.data_ptr() : nullptr;
        const uint64_t pc_rev = point_cloud->render_cache_revision;
        node->point_cloud = std::move(point_cloud);
        node->gaussian_count.store(point_count, std::memory_order_release);
        node->centroid = centroid;
        node->payload_hydration = PayloadHydrationState::Loaded;
        if (have_bounds && pc_rev != 0) {
            node->point_cloud_bounds_cache_ = SceneNode::PointCloudBoundsCache{
                .point_cloud = pc_ptr,
                .means = means_ptr,
                .count = point_count,
                .content_generation = bounds_generation_.load(std::memory_order_acquire),
                .revision = pc_rev,
                .min = pc_min,
                .max = pc_max,
                .valid = true,
                .has_bounds = true,
            };
        }

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added point cloud node '{}' (id={}, {} points)", name, id, point_count);
        return id;
    }

    NodeId Scene::addMesh(const std::string& name, std::shared_ptr<lfs::core::MeshData> mesh_data, const NodeId parent, Uuid* inserted_uuid) {
        if (!mesh_data) {
            LOG_WARN("Cannot add mesh node '{}': mesh data is null", name);
            return NULL_NODE;
        }
        if (parent != NULL_NODE) {
            const auto* parent_node = getNodeById(parent);
            if (!parent_node || !isSceneNodeParentCompatible(parent_node->type, NodeType::MESH))
                return NULL_NODE;
        }

        const std::string unique_name = makeUniqueNodeName(name_to_id_, name);

        const int64_t nv = mesh_data->vertex_count();
        const glm::vec3 centroid = [&] {
            if (nv == 0)
                return glm::vec3(0.0f);
            const auto mean = mesh_data->vertices.mean({0}, false);
            glm::vec3 result(
                mean.slice(0, 0, 1).item<float>(),
                mean.slice(0, 1, 2).item<float>(),
                mean.slice(0, 2, 3).item<float>());
            if (std::isnan(result.x) || std::isnan(result.y) || std::isnan(result.z))
                return glm::vec3(0.0f);
            return result;
        }();

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::MESH;
        node->name = unique_name;
        const int64_t nf = mesh_data->face_count();
        node->mesh = std::move(mesh_data);
        node->gaussian_count.store(static_cast<size_t>(nv), std::memory_order_release);
        node->centroid = centroid;
        node->payload_hydration = PayloadHydrationState::Loaded;

        const NodeId id = insertNode(std::move(node), false, std::nullopt, inserted_uuid);
        if (id != NULL_NODE)
            LOG_DEBUG("Added mesh node '{}' (id={}, {} vertices, {} faces)", unique_name, id, nv, nf);
        return id;
    }

    NodeId Scene::addCollision(const std::string& name, std::shared_ptr<const CollisionVolume> volume, NodeId parent) {
        const auto id = restoreNodeWithUuid({.uuid = generate_uuid_v4(), .type = NodeType::COLLISION, .name = makeUniqueNodeName(name_to_id_, name), .parent = parent, .collision = std::move(volume)});
        if (id == NULL_NODE)
            throw std::invalid_argument("Cannot add collision node: invalid name or parent");
        return id;
    }

    std::optional<Scene::CollisionSourceIdentity> Scene::collisionSourceIdentity(NodeId id) const {
        std::optional<std::shared_lock<std::shared_mutex>> lock;
        if (auto* mutex = liveModelMutex(); mutex && live_model_lock_depth() == 0)
            lock.emplace(*mutex);
        const auto* node = getNodeById(id);
        const auto* model = consolidated_ ? cached_combined_.get() : (node ? effectiveModel(*node) : nullptr);
        if (!node || node->type != NodeType::SPLAT || !model)
            return std::nullopt;
        return CollisionSourceIdentity{
            node->uuid, id, node->parent_id, collision_scene_epoch_,
            collision_content_generation_.load(std::memory_order_acquire), model,
            model->deleted_mask_version(), model->param_layout_generation(), getWorldTransform(id)};
    }

    CollisionSource Scene::captureCollisionSource(NodeId id, CollisionSourceIdentity* identity) const {
        std::optional<std::shared_lock<std::shared_mutex>> lock;
        if (auto* mutex = liveModelMutex(); mutex && live_model_lock_depth() == 0)
            lock.emplace(*mutex);
        noteLiveModelLockAcquired();
        struct DepthGuard {
            const Scene& scene;
            ~DepthGuard() { scene.noteLiveModelLockReleased(); }
        } depth_guard{*this};
        if (consolidated_)
            (void)getCombinedModel();
        const auto captured_identity = collisionSourceIdentity(id);
        if (!captured_identity)
            throw collisionError("collision.source_unavailable", "The selected splat payload is not loaded");
        (void)core::collisionInverse(captured_identity->world_transform);
        const auto* model = captured_identity->model;
        size_t begin = 0, count = model->size();
        if (consolidated_) {
            const auto slot = std::find_if(consolidated_node_slots_.begin(), consolidated_node_slots_.end(), [&](const auto& entry) {
                if (entry.id == id)
                    return true;
                begin += entry.gaussian_count;
                return false;
            });
            if (slot == consolidated_node_slots_.end() || begin > model->size() || slot->gaussian_count > model->size() - begin)
                throw collisionError("collision.source_unavailable", "The selected consolidated splat range is unavailable");
            count = slot->gaussian_count;
        }
        if (identity)
            *identity = *captured_identity;
        // Slice before cloning/activation; fence all reads before releasing writer exclusion.
        return core::captureCollisionSource(*model, captured_identity->world_transform, begin, count);
    }

    NodeId Scene::addCropBox(const std::string& name, const NodeId parent_id, const CropRole role) {
        assert(parent_id != NULL_NODE && "CropBox must have a parent splat node");

        const auto* parent = getNodeById(parent_id);
        if (!parent) {
            LOG_WARN("Cannot add cropbox '{}': parent id {} does not exist", name, parent_id);
            return NULL_NODE;
        }
        if (!isSceneNodeParentCompatible(parent->type, NodeType::CROPBOX)) {
            LOG_WARN("Cannot add cropbox '{}': parent is incompatible", name);
            return NULL_NODE;
        }
        if (const NodeId existing = getCropForRole(parent_id, role, NodeType::CROPBOX); existing != NULL_NODE) {
            return existing;
        }

        const std::string unique_name = makeUniqueNodeName(name_to_id_, name);

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent_id;
        node->type = NodeType::CROPBOX;
        node->name = unique_name;
        node->cropbox = std::make_unique<CropBoxData>();
        node->cropbox->role = role;

        glm::vec3 bounds_min, bounds_max;
        if (getNodeBounds(parent_id, bounds_min, bounds_max)) {
            const glm::vec3 center = (bounds_min + bounds_max) * 0.5f;
            const glm::vec3 half_size = glm::max((bounds_max - bounds_min) * 0.5f, glm::vec3(1e-4f));
            node->cropbox->min = -half_size;
            node->cropbox->max = half_size;
            node->local_transform = glm::translate(glm::mat4(1.0f), center);
        }

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added cropbox node '{}' (id={}) as child of node id={}", unique_name, id, parent_id);
        return id;
    }

    NodeId Scene::addEllipsoid(const std::string& name, const NodeId parent_id, const CropRole role) {
        assert(parent_id != NULL_NODE && "Ellipsoid must have a parent splat node");

        const auto* parent = getNodeById(parent_id);
        if (!parent) {
            LOG_WARN("Cannot add ellipsoid '{}': parent id {} does not exist", name, parent_id);
            return NULL_NODE;
        }
        if (!isSceneNodeParentCompatible(parent->type, NodeType::ELLIPSOID)) {
            LOG_WARN("Cannot add ellipsoid '{}': parent is incompatible", name);
            return NULL_NODE;
        }
        if (const NodeId existing = getCropForRole(parent_id, role, NodeType::ELLIPSOID); existing != NULL_NODE) {
            return existing;
        }

        const std::string unique_name = makeUniqueNodeName(name_to_id_, name);

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent_id;
        node->type = NodeType::ELLIPSOID;
        node->name = unique_name;
        node->ellipsoid = std::make_unique<EllipsoidData>();
        node->ellipsoid->role = role;

        glm::vec3 bounds_min, bounds_max;
        if (getNodeBounds(parent_id, bounds_min, bounds_max)) {
            const glm::vec3 size = bounds_max - bounds_min;
            node->ellipsoid->radii = size * 0.5f;
            const glm::vec3 center = (bounds_min + bounds_max) * 0.5f;
            node->local_transform = glm::translate(glm::mat4(1.0f), center);
        }

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added ellipsoid node '{}' (id={}) as child of node id={}", unique_name, id, parent_id);
        return id;
    }

    NodeId Scene::addCropPolygon(const std::string& name, const NodeId parent_id, CropPolygonData data,
                                 const glm::mat4& local_transform) {
        const auto* parent = getNodeById(parent_id);
        if (!parent) {
            LOG_WARN("Cannot add crop polygon '{}': parent id {} does not exist", name, parent_id);
            return NULL_NODE;
        }
        if (!isSceneNodeParentCompatible(parent->type, NodeType::CROP_POLYGON)) {
            LOG_WARN("Cannot add crop polygon '{}': parent is not a splat or point cloud", name);
            return NULL_NODE;
        }
        if (const NodeId existing = getCropForRole(parent_id, data.role, NodeType::CROP_POLYGON); existing != NULL_NODE) {
            return existing;
        }
        if (!crop_polygon::isValidOutline(data.vertices) || !crop_polygon::isValidHalfDepth(data.half_depth)) {
            LOG_WARN("Cannot add crop polygon '{}': the outline or depth is degenerate", name);
            return NULL_NODE;
        }

        const std::string unique_name = makeUniqueNodeName(name_to_id_, name);

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent_id;
        node->type = NodeType::CROP_POLYGON;
        node->name = unique_name;
        node->crop_polygon = std::make_unique<CropPolygonData>(std::move(data));
        node->local_transform = local_transform;

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added crop polygon node '{}' (id={}) as child of node id={}", unique_name, id, parent_id);
        return id;
    }

    NodeId Scene::addDataset(const std::string& name) {
        auto node = std::make_unique<SceneNode>();
        node->parent_id = NULL_NODE;
        node->type = NodeType::DATASET;
        node->name = name;

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added dataset node '{}' (id={})", name, id);
        return id;
    }

    NodeId Scene::addCameraGroup(const std::string& name, const NodeId parent, const size_t camera_count) {
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::CAMERA_GROUP;
        node->name = name;
        node->gaussian_count.store(camera_count, std::memory_order_release);

        const NodeId id = insertNode(std::move(node));
        if (id != NULL_NODE)
            LOG_DEBUG("Added camera group '{}' (id={}, {} cameras)", name, id, camera_count);
        return id;
    }

    NodeId Scene::addCamera(const std::string& name, const NodeId parent,
                            std::shared_ptr<lfs::core::Camera> camera,
                            const bool training_enabled) {
        assert(camera && "Camera object cannot be null");

        const std::string unique_name = makeUniqueNodeName(name_to_id_, name);

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::CAMERA;
        node->name = unique_name;
        node->camera = std::move(camera);
        node->camera_uid = node->camera->uid();
        node->training_enabled = training_enabled;
        syncCameraNodeAssetPaths(*node);

        const NodeId id = insertNode(std::move(node));
        return id;
    }

    NodeId Scene::addKeyframeGroup(const std::string& name, const NodeId parent) {
        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::KEYFRAME_GROUP;
        node->name = name;

        return insertNode(std::move(node));
    }

    NodeId Scene::addKeyframe(const std::string& name, const NodeId parent, std::unique_ptr<KeyframeData> data) {
        assert(data && "KeyframeData cannot be null");

        auto node = std::make_unique<SceneNode>();
        node->parent_id = parent;
        node->type = NodeType::KEYFRAME;
        node->name = name;
        node->keyframe = std::move(data);

        const auto& kf = *node->keyframe;
        const glm::mat3 rot_mat = glm::mat3_cast(kf.rotation);
        glm::mat4 transform(rot_mat);
        transform[3] = glm::vec4(kf.position, 1.0f);
        node->local_transform = transform;

        return insertNode(std::move(node));
    }

    NodeId Scene::restoreNodeWithUuid(RestoreNodeDesc desc) {
        if (desc.uuid.is_nil()) {
            LOG_ERROR("Cannot restore node '{}': UUID is nil", desc.name);
            return NULL_NODE;
        }
        if (uuid_to_id_.contains(desc.uuid)) {
            LOG_ERROR("Cannot restore node '{}': UUID {} is already live",
                      desc.name,
                      desc.uuid.to_string());
            return NULL_NODE;
        }
        if (desc.name.empty()) {
            LOG_ERROR("Cannot restore node with UUID {}: name is empty", desc.uuid.to_string());
            return NULL_NODE;
        }
        if (desc.parent != NULL_NODE) {
            const auto* parent = getNodeById(desc.parent);
            if (!parent) {
                LOG_ERROR("Cannot restore node '{}': parent id {} does not exist", desc.name, desc.parent);
                return NULL_NODE;
            }
            if (!isSceneNodeParentCompatible(parent->type, desc.type)) {
                LOG_ERROR("Cannot restore node '{}': parent is incompatible", desc.name);
                return NULL_NODE;
            }
        }

        auto node = std::make_unique<SceneNode>();
        node->uuid = desc.uuid;
        node->parent_id = desc.parent;
        node->type = desc.type;
        node->name = std::move(desc.name);
        node->gaussian_count.store(desc.gaussian_count, std::memory_order_release);
        node->local_transform.set(desc.local_transform, false);
        node->visible.set(desc.visible, false);
        node->locked.set(desc.locked, false);
        node->training_enabled = desc.training_enabled;
        node->payload_diverged = desc.payload_diverged;
        node->point_cloud_source = desc.point_cloud_source;
        node->payload_hydration = desc.payload_hydration;
        node->georef_pose = std::move(desc.georef_pose);

        switch (desc.type) {
        case NodeType::COLLISION:
            if (!desc.collision)
                throw std::invalid_argument("Cannot restore collision: payload is missing");
            node->collision = std::move(desc.collision);
            break;
        case NodeType::SPLAT:
            if (!desc.model &&
                desc.payload_hydration == PayloadHydrationState::Loaded) {
                LOG_ERROR("Cannot restore splat node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            node->model = std::move(desc.model);
            break;
        case NodeType::POINTCLOUD:
            if (!desc.point_cloud &&
                desc.payload_hydration == PayloadHydrationState::Loaded) {
                LOG_ERROR("Cannot restore point-cloud node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            node->point_cloud = std::move(desc.point_cloud);
            break;
        case NodeType::MESH:
            if (!desc.mesh &&
                desc.payload_hydration == PayloadHydrationState::Loaded) {
                LOG_ERROR("Cannot restore mesh node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            node->mesh = std::move(desc.mesh);
            break;
        case NodeType::CROPBOX:
            if (!desc.cropbox) {
                LOG_ERROR("Cannot restore crop-box node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            node->cropbox = std::move(desc.cropbox);
            break;
        case NodeType::ELLIPSOID:
            if (!desc.ellipsoid) {
                LOG_ERROR("Cannot restore ellipsoid node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            node->ellipsoid = std::move(desc.ellipsoid);
            break;
        case NodeType::CROP_POLYGON:
            if (!desc.crop_polygon) {
                LOG_ERROR("Cannot restore crop polygon node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            if (!crop_polygon::isValidOutline(desc.crop_polygon->vertices) ||
                !crop_polygon::isValidHalfDepth(desc.crop_polygon->half_depth)) {
                LOG_ERROR("Cannot restore crop polygon node '{}': the outline or depth is degenerate", node->name);
                return NULL_NODE;
            }
            node->crop_polygon = std::move(desc.crop_polygon);
            break;
        case NodeType::CAMERA:
            if (!desc.camera) {
                LOG_ERROR("Cannot restore camera node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            node->camera = std::move(desc.camera);
            node->camera_uid = node->camera->uid();
            syncCameraNodeAssetPaths(*node);
            break;
        case NodeType::KEYFRAME:
            if (!desc.keyframe) {
                LOG_ERROR("Cannot restore keyframe node '{}': payload is missing", node->name);
                return NULL_NODE;
            }
            node->keyframe = std::move(desc.keyframe);
            break;
        case NodeType::GROUP:
        case NodeType::DATASET:
        case NodeType::CAMERA_GROUP:
        case NodeType::IMAGE_GROUP:
        case NodeType::IMAGE:
        case NodeType::KEYFRAME_GROUP:
        case NodeType::PLY_SEQUENCE:
            break;
        }
        if (node->payload_hydration ==
                PayloadHydrationState::NotApplicable &&
            ((node->type == NodeType::SPLAT && node->model) ||
             (node->type == NodeType::POINTCLOUD && node->point_cloud) ||
             (node->type == NodeType::MESH && node->mesh))) {
            node->payload_hydration = PayloadHydrationState::Loaded;
        }

        const std::string restored_name = node->name;
        const Uuid restored_uuid = node->uuid;
        const NodeId id = insertNode(std::move(node), true, desc.preferred_id);
        if (id != NULL_NODE) {
            LOG_TRACE("Restored node '{}' (id={}, uuid={})",
                      restored_name,
                      id,
                      restored_uuid.to_string());
        }
        return id;
    }

    std::unique_ptr<Scene> Scene::createRestoreStage(Scene& target) {
        return std::unique_ptr<Scene>(
            new Scene(RestoreStageTag{}, target));
    }

    void Scene::installRestoreSelectionState(
        RestoreSelectionState state) noexcept {
        assert(transaction_depth_ == 0);
        [[maybe_unused]] const auto valid_mask =
            [](const std::shared_ptr<Tensor>& mask,
               const size_t expected) {
                return !mask ||
                       (mask->is_valid() && mask->ndim() == 1 &&
                        mask->dtype() == DataType::UInt8 &&
                        mask->numel() == expected);
            };
        assert(valid_mask(
            state.splat_mask,
            currentSelectionCapacity(SelectionDomain::Splat)));
        assert(valid_mask(
            state.point_cloud_mask,
            currentSelectionCapacity(SelectionDomain::PointCloud)));
        assert(state.has_splat_selection ==
               static_cast<bool>(state.splat_mask));
        assert(state.has_point_cloud_selection ==
               static_cast<bool>(state.point_cloud_mask));

        selection_mask_.swap(state.splat_mask);
        point_cloud_selection_mask_.swap(state.point_cloud_mask);
        selection_groups_.swap(state.groups);
        active_selection_group_ = state.active_group_id;
        next_group_id_ = state.next_group_id;
        if (selection_groups_.empty()) {
            selection_groups_.push_back(defaultSelectionGroup());
            active_selection_group_ = selection_groups_.back().id;
            next_group_id_ = static_cast<uint8_t>(selection_groups_.back().id + 1);
        }
        has_selection_ = state.has_splat_selection;
        has_point_cloud_selection_ =
            state.has_point_cloud_selection;
        selected_count_ = 0;
        for (const auto& group : selection_groups_) {
            selected_count_ += group.count;
        }
        selected_count_valid_ = true;
        selection_group_counts_dirty_ = false;
    }

    std::unique_ptr<Scene> Scene::commitRestoreStage(
        std::unique_ptr<Scene> staged) noexcept {
        assert(staged);
        assert(staged->restore_staging_);
        assert(staged->restore_target_ == this);
        assert(!restore_staging_);
        assert(transaction_depth_ == 0);

        point_cloud_update_epoch_->fetch_add(1, std::memory_order_release);
        prepared_point_cloud_render_.swap(staged->prepared_point_cloud_render_);
        std::swap(prepared_point_cloud_render_generation_, staged->prepared_point_cloud_render_generation_);
        // The restore swaps the entire node graph. Join the worker before the
        // old graph moves into the returned Scene, so a later destruction of
        // that graph cannot race reads from the target's captured inputs.
        pollCombinedModelBuild();

        ++collision_scene_epoch_;
        nodes_.swap(staged->nodes_);
        id_to_index_.swap(staged->id_to_index_);
        name_to_id_.swap(staged->name_to_id_);
        uuid_to_id_.swap(staged->uuid_to_id_);
        std::swap(next_node_id_, staged->next_node_id_);

        cached_combined_.swap(staged->cached_combined_);
        cached_combined_node_ids_.swap(staged->cached_combined_node_ids_);
        cached_transform_indices_.swap(
            staged->cached_transform_indices_);
        cached_visible_selection_indices_.swap(
            staged->cached_visible_selection_indices_);
        cached_transforms_.swap(staged->cached_transforms_);
        consolidated_node_slots_.swap(
            staged->consolidated_node_slots_);
        single_node_model_ = staged->single_node_model_;
        single_node_id_ = staged->single_node_id_;
        consolidated_ = staged->consolidated_;
        ++consolidated_generation_;
        model_cache_valid_.store(false, std::memory_order_release);
        transform_cache_valid_.store(false, std::memory_order_release);

        selection_mask_.swap(staged->selection_mask_);
        point_cloud_selection_mask_.swap(
            staged->point_cloud_selection_mask_);
        selection_groups_.swap(staged->selection_groups_);
        active_selection_group_ = staged->active_selection_group_;
        next_group_id_ = staged->next_group_id_;
        has_selection_ = staged->has_selection_;
        has_point_cloud_selection_ =
            staged->has_point_cloud_selection_;
        selected_count_ = staged->selected_count_;
        selected_count_valid_ = false;
        ++selection_generation_;
        selection_group_counts_dirty_ =
            staged->selection_group_counts_dirty_;

        initial_point_cloud_.swap(staged->initial_point_cloud_);
        std::swap(training_data_origin_, staged->training_data_origin_);
        scene_center_.~Tensor();
        std::construct_at(
            &scene_center_, std::move(staged->scene_center_));
        images_have_alpha_ = staged->images_have_alpha_;
        point_cloud_modified_ = staged->point_cloud_modified_;
        std::swap(training_model_uuid_,
                  staged->training_model_uuid_);
        training_model_node_.swap(
            staged->training_model_node_);

        pending_mutations_ = 0;
        transaction_depth_ = 0;
        pending_document_change_ = false;
        pending_selection_resize_ = false;
        transient_transaction_depth_ = 0;
        ++camera_list_generation_;
        ++camera_training_generation_;
        return staged;
    }

    Scene::PayloadHydrationCommitReport
    Scene::commitPayloadHydrationStage(
        std::unique_ptr<Scene> staged,
        const bool install_selection) noexcept {
        assert(staged);
        assert(staged->restore_staging_);
        assert(staged->restore_target_ == this);
        assert(!restore_staging_);
        assert(transaction_depth_ == 0);

        PayloadHydrationCommitReport report;
        for (auto& staged_node : staged->nodes_) {
            if (!staged_node) {
                continue;
            }
            const bool is_payload_unit =
                staged_node->type == NodeType::SPLAT ||
                staged_node->type == NodeType::POINTCLOUD ||
                staged_node->type == NodeType::MESH;
            if (!is_payload_unit) {
                continue;
            }

            auto* live = getNodeByUuid(staged_node->uuid);
            if (!live ||
                live->type != staged_node->type ||
                live->payload_hydration !=
                    PayloadHydrationState::Unloaded) {
                ++report.invalidated_units;
                continue;
            }

            bool has_payload = false;
            switch (staged_node->type) {
            case NodeType::SPLAT:
                has_payload = static_cast<bool>(
                    staged_node->model);
                if (has_payload) {
                    (void)retireCombinedModelIfInFlight(
                        std::move(live->model));
                    live->model =
                        std::move(staged_node->model);
                    live->gaussian_count.store(
                        static_cast<std::size_t>(
                            live->model->size()),
                        std::memory_order_release);
                }
                break;
            case NodeType::POINTCLOUD:
                has_payload = static_cast<bool>(
                    staged_node->point_cloud);
                if (has_payload) {
                    live->point_cloud =
                        std::move(
                            staged_node->point_cloud);
                    live->gaussian_count.store(
                        static_cast<std::size_t>(
                            live->point_cloud->size()),
                        std::memory_order_release);
                }
                break;
            case NodeType::MESH:
                has_payload = static_cast<bool>(
                    staged_node->mesh);
                if (has_payload) {
                    live->mesh =
                        std::move(staged_node->mesh);
                    live->gaussian_count.store(
                        static_cast<std::size_t>(
                            live->mesh->vertex_count()),
                        std::memory_order_release);
                }
                break;
            default:
                break;
            }
            if (!has_payload) {
                ++report.invalidated_units;
                continue;
            }
            live->centroid = staged_node->centroid;
            live->payload_hydration =
                PayloadHydrationState::Loaded;
            ++report.hydrated_units;
        }

        if (report.hydrated_units > 0) {
            if (consolidated_) {
                consolidated_ = false;
                consolidated_node_slots_.clear();
                ++consolidated_generation_;
            }
            cached_combined_.reset();
            cached_combined_includes_hidden_ = false;
            single_node_model_ = nullptr;
            invalidateCache();
        }

        std::size_t point_count = 0;
        for (const auto& node : nodes_) {
            if (node &&
                node->type ==
                    NodeType::POINTCLOUD &&
                node->point_cloud) {
                point_count +=
                    static_cast<std::size_t>(
                        node->point_cloud->size());
            }
        }
        const auto mask_matches =
            [](const std::shared_ptr<Tensor>& mask,
               const std::size_t expected) {
                return !mask ||
                       (mask->is_valid() &&
                        mask->ndim() == 1 &&
                        mask->numel() == expected);
            };
        const bool can_install_selection =
            install_selection &&
            mask_matches(
                staged->selection_mask_,
                getSelectionGaussianCount()) &&
            mask_matches(
                staged->point_cloud_selection_mask_,
                point_count);
        if (can_install_selection) {
            selection_mask_.swap(
                staged->selection_mask_);
            point_cloud_selection_mask_.swap(
                staged->point_cloud_selection_mask_);
            selection_groups_.swap(
                staged->selection_groups_);
            active_selection_group_ =
                staged->active_selection_group_;
            next_group_id_ =
                staged->next_group_id_;
            has_selection_ =
                staged->has_selection_;
            has_point_cloud_selection_ =
                staged->has_point_cloud_selection_;
            selected_count_ = staged->selected_count_;
            selection_group_counts_dirty_ =
                staged->selection_group_counts_dirty_;
            report.selection_installed = true;
        } else {
            const auto clear_mismatched =
                [](std::shared_ptr<Tensor>& mask,
                   bool& has_selection,
                   const std::size_t expected) {
                    if (mask &&
                        (!mask->is_valid() ||
                         mask->ndim() != 1 ||
                         mask->numel() != expected)) {
                        mask.reset();
                        has_selection = false;
                    }
                };
            clear_mismatched(
                selection_mask_,
                has_selection_,
                getSelectionGaussianCount());
            clear_mismatched(
                point_cloud_selection_mask_,
                has_point_cloud_selection_,
                point_count);
            selection_group_counts_dirty_ = true;
        }
        {
            std::unique_lock lock(selection_mutex_);
            selected_count_valid_ = false;
        }
        return report;
    }

    void Scene::removeKeyframeNodes() {
        Transaction tx(*this);
        std::vector<NodeId> to_remove;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::KEYFRAME || node->type == NodeType::KEYFRAME_GROUP) {
                to_remove.push_back(node->id);
            }
        }
        for (auto it = to_remove.rbegin(); it != to_remove.rend(); ++it) {
            removeNodeInternal(*it, false);
        }
    }

    std::string Scene::duplicateNode(const std::string& name,
                                     std::unordered_map<NodeId, NodeId>* duplicated_nodes,
                                     const std::unordered_set<NodeId>& streamed_frames) {
        const auto* src_node = getNode(name);
        if (!src_node)
            return "";

        bool duplicates_splat_range = false;
        bool skipped_training_data = false;
        std::vector<NodeId> pending{src_node->id};
        while (!pending.empty()) {
            const NodeId current_id = pending.back();
            pending.pop_back();
            const auto* current = getNodeById(current_id);
            if (!current) {
                continue;
            }
            if (static_cast<bool>(current->locked)) {
                LOG_WARN("Cannot duplicate '{}': node is locked", current->name);
                return "";
            }
            if (current->type == NodeType::PLY_SEQUENCE && !duplicated_nodes)
                return {};
            if (current->type == NodeType::SPLAT &&
                current->gaussian_count.load(std::memory_order_acquire) > 0) {
                duplicates_splat_range = true;
            }
            pending.insert(pending.end(), current->children.begin(), current->children.end());
        }

        std::optional<PerNodeSelectionSlices> selection_slices;
        if (duplicates_splat_range) {
            selection_slices = capturePerNodeSelectionSlices();
        }

        const auto generate_unique_name = [this](const std::string& base_name) -> std::string {
            std::string new_name = base_name + "_copy";
            int counter = 2;
            while (name_to_id_.contains(new_name)) {
                new_name = base_name + "_copy_" + std::to_string(counter++);
            }
            return new_name;
        };

        const auto report_skipped_training_data = [] {
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = lfs::make_error({
                    .code = lfs::ErrorCode::FailedPrecondition,
                    .domain = lfs::ErrorDomain::App,
                    .severity = lfs::Severity::Info,
                    .user_message = LOC("notification.duplicate_training_data_skipped"),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }),
                .surface = lfs::ErrorSurface::StatusOnly,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
        };

        const auto is_training_data = [](const NodeType type) {
            return type == NodeType::DATASET || type == NodeType::CAMERA_GROUP ||
                   type == NodeType::CAMERA || type == NodeType::IMAGE_GROUP || type == NodeType::IMAGE;
        };
        if (is_training_data(src_node->type)) {
            report_skipped_training_data();
            return {};
        }

        std::function<NodeId(NodeId, NodeId, const glm::mat4*, bool)> duplicate_recursive =
            [&](const NodeId src_id, const NodeId parent_id,
                const glm::mat4* skipped_transform, const bool skipped_visible) -> NodeId {
            const auto* src = getNodeById(src_id);
            if (!src)
                return NULL_NODE;

            const std::string src_name_copy = src->name;
            const Uuid src_uuid = src->uuid;
            const NodeType src_type = src->type;
            const glm::mat4 src_transform = skipped_transform ? *skipped_transform * src->local_transform.get() : src->local_transform.get();
            const bool src_visible = skipped_visible && src->visible;
            const bool src_locked = src->locked;
            const std::vector<NodeId> src_children = src->children;

            if (is_training_data(src_type)) {
                skipped_training_data = true;
                // Keep render descendants in place when omitting their training-data parent.
                for (const NodeId child_id : src_children)
                    duplicate_recursive(child_id, parent_id, &src_transform, src_visible);
                return NULL_NODE;
            }

            const std::string new_name = generate_unique_name(src_name_copy);
            const bool sequence_frame = streamed_frames.contains(src_id) && src_id != src_node->id;

            NodeId new_id = NULL_NODE;
            if (src_type == NodeType::GROUP) {
                new_id = addGroup(new_name, parent_id);
            } else if (src_type == NodeType::KEYFRAME_GROUP) {
                new_id = addKeyframeGroup(new_name, parent_id);
            } else if (src_type == NodeType::PLY_SEQUENCE) {
                new_id = addPlySequence(new_name, parent_id, src->gaussian_count.load(std::memory_order_acquire));
            } else if (sequence_frame) {
                // Source-backed frames remain lazy unless they carry edits or a selection.
                const bool edited = src->payload_diverged || (src->model && src->model->has_deleted_mask());
                if (src->model && (edited || (selection_slices && selection_slices->contains(src_uuid)))) {
                    new_id = addSplat(new_name, std::make_unique<SplatData>(src->model->clone()), parent_id);
                    if (edited)
                        markPayloadDiverged(new_id);
                } else {
                    new_id = addSplatPlaceholder(new_name, parent_id);
                }
            } else if (src_type == NodeType::KEYFRAME && src->keyframe) {
                new_id = addKeyframe(new_name, parent_id, std::make_unique<KeyframeData>(*src->keyframe));
            } else if (src_type == NodeType::CROPBOX) {
                const auto* src_for_cropbox = getNodeById(src_id);
                if (src_for_cropbox && src_for_cropbox->cropbox && parent_id != NULL_NODE) {
                    new_id = addCropBox(new_name, parent_id, src_for_cropbox->cropbox->role);
                    if (auto* new_node = getNodeById(new_id)) {
                        if (new_node->cropbox) {
                            *new_node->cropbox = *src_for_cropbox->cropbox;
                        }
                    }
                }
            } else if (src_type == NodeType::ELLIPSOID) {
                const auto* src_for_ellipsoid = getNodeById(src_id);
                if (src_for_ellipsoid && src_for_ellipsoid->ellipsoid && parent_id != NULL_NODE) {
                    new_id = addEllipsoid(new_name, parent_id, src_for_ellipsoid->ellipsoid->role);
                    if (auto* new_node = getNodeById(new_id)) {
                        if (new_node->ellipsoid) {
                            *new_node->ellipsoid = *src_for_ellipsoid->ellipsoid;
                        }
                    }
                }
            } else if (src_type == NodeType::CROP_POLYGON) {
                // Drawn in a camera plane for one splat; duplicates start without it.
                return NULL_NODE;
            } else if (src_type == NodeType::POINTCLOUD && src->point_cloud) {
                auto cloned = std::make_shared<PointCloud>(*src->point_cloud);
                for (auto member : {&PointCloud::means, &PointCloud::colors, &PointCloud::normals,
                                    &PointCloud::reflectivity, &PointCloud::sh0, &PointCloud::shN,
                                    &PointCloud::opacity, &PointCloud::scaling, &PointCloud::rotation}) {
                    auto& tensor = cloned.get()->*member;
                    if (tensor.is_valid())
                        tensor = tensor.clone();
                }
                new_id = addPointCloud(new_name, std::move(cloned), parent_id);
            } else if (src_type == NodeType::COLLISION && src->collision) {
                new_id = addCollision(new_name, src->collision, parent_id);
            } else if (src_type == NodeType::MESH) {
                const auto* src_for_mesh = getNodeById(src_id);
                if (src_for_mesh && src_for_mesh->mesh) {
                    const auto& sm = *src_for_mesh->mesh;
                    auto cloned = std::make_shared<MeshData>();
                    cloned->vertices = sm.vertices.clone();
                    cloned->indices = sm.indices.clone();
                    if (sm.has_normals())
                        cloned->normals = sm.normals.clone();
                    if (sm.has_tangents())
                        cloned->tangents = sm.tangents.clone();
                    if (sm.has_texcoords())
                        cloned->texcoords = sm.texcoords.clone();
                    if (sm.has_colors())
                        cloned->colors = sm.colors.clone();
                    cloned->materials = sm.materials;
                    cloned->submeshes = sm.submeshes;
                    cloned->texture_images = sm.texture_images;
                    new_id = addMesh(new_name, std::move(cloned), parent_id);
                }
            } else {
                const auto* src_for_model = getNodeById(src_id);
                if (src_for_model && src_for_model->model) {
                    const auto& model = *src_for_model->model;
                    auto cloned = model.has_temporal_motion()
                                      ? std::make_unique<SplatData>(model.clone())
                                      : mergeSplatsWithTransforms({{&model, glm::mat4{1.0f}}}, MergeStorageMode::Clone);
                    if (cloned) {
                        new_id = addSplat(new_name, std::move(cloned), parent_id);
                        markPayloadDiverged(new_id);
                    }
                }
            }

            if (auto* new_node = getNodeById(new_id)) {
                new_node->local_transform.setQuiet(src_transform);
                new_node->visible.setQuiet(src_visible);
                new_node->locked.setQuiet(src_locked);
                new_node->point_cloud_source = getNodeById(src_id)->point_cloud_source;
                new_node->transform_dirty = true;
            }

            if (new_id == NULL_NODE) {
                return NULL_NODE;
            }

            if (duplicated_nodes)
                duplicated_nodes->emplace(src_id, new_id);

            if (src_type == NodeType::SPLAT && selection_slices) {
                const auto source_slice = selection_slices->find(src_uuid);
                if (source_slice != selection_slices->end()) {
                    const auto* duplicated = getNodeById(new_id);
                    assert(duplicated && !duplicated->uuid.is_nil());
                    const auto& source_model = *getNodeById(src_id)->model;
                    // The static merge compacts masks. Exact clones retain the original row order.
                    auto cloned_slice = !sequence_frame && !source_model.has_temporal_motion() && source_model.has_deleted_mask()
                                            ? source_slice->second.index_select(
                                                  0, source_model.deleted().logical_not().to(source_slice->second.device()))
                                            : source_slice->second.clone();
                    const auto [slice_it, inserted] =
                        selection_slices->emplace(duplicated->uuid, std::move(cloned_slice));
                    (void)slice_it;
                    assert(inserted);
                }
            }

            for (const NodeId child_id : src_children) {
                duplicate_recursive(child_id, new_id, nullptr, true);
            }

            return new_id;
        };

        const NodeId src_id = src_node->id;
        const NodeId src_parent_id = src_node->parent_id;
        const auto* src_parent = getNodeById(src_parent_id);
        const bool duplicate_as_still = src_parent && streamed_frames.contains(src_id);
        const glm::mat4 parent_transform = duplicate_as_still ? src_parent->local_transform.get() : glm::mat4{1.0f};
        const NodeId result_id = duplicate_as_still
                                     ? duplicate_recursive(src_id, src_parent->parent_id, &parent_transform, src_parent->visible)
                                     : duplicate_recursive(src_id, src_parent_id, nullptr, true);
        if (result_id == NULL_NODE) {
            return "";
        }

        const auto* result_node = getNodeById(result_id);
        const std::string result_name = result_node ? result_node->name : "";

        if (selection_slices) {
            applyPerNodeSelectionSlices(*selection_slices);
        }

        notifyMutation(MutationType::NODE_ADDED);
        if (skipped_training_data)
            report_skipped_training_data();
        LOG_DEBUG("Duplicated node '{}' as '{}'", name, result_name);
        return result_name;
    }

    std::string Scene::mergeGroup(const NodeId group_id) {
        if (group_id == NULL_NODE) {
            return "";
        }

        const auto* const group_node = getNodeById(group_id);
        if (!group_node) {
            return "";
        }
        const std::string group_name = group_node->name;
        assert(!group_name.empty());
        if (group_node->type != NodeType::GROUP) {
            return "";
        }

        const bool group_visible = group_node->visible;
        const auto splats = collectGroupMergeInputs(*this, group_id);
        if (!splats) {
            LOG_WARN("Cannot merge '{}': {}", group_name, splats.error());
            return {};
        }
        const auto removal_plan = planGroupMergeRemoval(*this, group_id);
        const NodeId parent_id = group_node->parent_id;
        auto merged = mergeSplatsWithTransforms(*splats, MergeStorageMode::CloneGroupPlayback);
        if (!merged) {
            return "";
        }

        Transaction txn(*this);
        removeGroupForMerge(*this, removal_plan);
        const NodeId merged_id = addSplat(group_name, std::move(merged), parent_id);
        if (merged_id == NULL_NODE) {
            LOG_ERROR("Failed to add merged group '{}'", group_name);
            return "";
        }
        if (auto* merged_node = getNodeById(merged_id))
            merged_node->visible.setQuiet(group_visible);
        assert(getNodeIdByName(group_name) == merged_id);
        markPayloadDiverged(merged_id);

        return group_name;
    }

    std::string Scene::mergeGroup(std::string group_name) {
        const NodeId group_id = getNodeIdByName(group_name);
        if (group_id == NULL_NODE) {
            return "";
        }
        return mergeGroup(group_id);
    }

    std::unique_ptr<lfs::core::SplatData> Scene::mergeSplatsWithTransforms(
        const std::vector<std::pair<const lfs::core::SplatData*, glm::mat4>>& splats,
        const MergeStorageMode storage_mode,
        const int sh_degree_limit) {
        if (splats.empty() ||
            (storage_mode == MergeStorageMode::CloneGroupPlayback && !validateGroupMergePlayback(splats))) {
            return nullptr;
        }

        LFS_ASSERT_MSG(splats.front().first, "Merged model must be valid");
        const auto backend = gpu_backend_of(splats.front().first->means_raw());
        const GpuBackendScope backend_scope(backend.value_or(default_gpu_backend()));
        for (const auto& [model, matrix] : splats)
            LFS_ASSERT_MSG(model && model->means_raw().device() == splats.front().first->means_raw().device() &&
                               gpu_backend_of(model->means_raw()) == backend,
                           "Merged models must share one tensor backend");
        if (sh_degree_limit < -1 || sh_degree_limit > 3)
            throw std::invalid_argument("SH degree limit must be -1 or between 0 and 3.");

        // Only the single-identity borrow keeps an LOD tree; every other result is flat, so LOD
        // sources contribute their leaves with real opacity instead of interior nodes.
        const auto has_lod_tree = [](const auto& entry) {
            return entry.first->lod_tree && entry.first->lod_tree->has_tree();
        };
        const bool keeps_lod_tree = storage_mode == MergeStorageMode::BorrowSingleIdentity &&
                                    splats.size() == 1 && splats.front().second == glm::mat4{1.0f} &&
                                    !splats.front().first->has_deleted_mask();
        if (!keeps_lod_tree && std::any_of(splats.begin(), splats.end(), has_lod_tree)) {
            std::vector<lfs::core::SplatData> leaves;
            leaves.reserve(splats.size());
            std::vector<std::pair<const lfs::core::SplatData*, glm::mat4>> flat_splats;
            flat_splats.reserve(splats.size());
            for (const auto& entry : splats) {
                if (!has_lod_tree(entry)) {
                    flat_splats.push_back(entry);
                    continue;
                }
                auto extracted = lfs::core::extract_lod_leaves(*entry.first);
                if (!extracted) {
                    LOG_ERROR("Cannot merge an LOD model: {}", lfs::format_for_developer(extracted.error()));
                    return nullptr;
                }
                if (extracted->size() == 0)
                    continue;
                leaves.push_back(std::move(*extracted));
                flat_splats.emplace_back(&leaves.back(), entry.second);
            }
            if (flat_splats.empty())
                return nullptr;
            // A lone leaf set is already a private copy, so it can be borrowed.
            const auto flat_mode = flat_splats.size() == 1 && !leaves.empty()
                                       ? MergeStorageMode::BorrowSingleIdentity
                                       : storage_mode;
            return mergeSplatsWithTransforms(flat_splats, flat_mode, sh_degree_limit);
        }

        const auto storage_degree = [sh_degree_limit](const lfs::core::SplatData& model) {
            return model.sh_degree_for_export(sh_degree_limit);
        };
        const auto limit_degree = [sh_degree_limit, &storage_degree](std::unique_ptr<lfs::core::SplatData> result) {
            if (result && sh_degree_limit >= 0) {
                // Match effectiveRenderShDegree: dormant stored bands must not
                // contribute to an export of the current rendered appearance.
                const int effective = storage_degree(*result);
                if (result->get_max_sh_degree() > effective)
                    result->set_sh_degree(effective);
            }
            return result;
        };

        const auto shN_requires_float_materialize = [](const lfs::core::SplatData& src) {
            return src.shN_raw().is_valid() && src.shN_raw().numel() > 0 &&
                   (src.shN_raw().dtype() != lfs::core::DataType::Float32 ||
                    src.shN_value_quantized() || src.shN_ieee_f16());
        };

        const auto temporal = std::ranges::find_if(splats, [](const auto& entry) { return entry.first->has_temporal_motion(); });
        if (temporal != splats.end() && (splats.size() == 1 || storage_mode != MergeStorageMode::CloneGroupPlayback)) {
            if (splats.size() != 1)
                throw std::invalid_argument("Merging temporal splats is unsupported; export the selected asset separately");
            const auto& [source, world] = splats.front();
            if (source->has_deleted_mask() && source->visible_count() == 0)
                return nullptr;
            if (storage_mode == MergeStorageMode::BorrowSingleIdentity && world == glm::mat4(1.0f) &&
                !source->has_deleted_mask()) {
                auto result = std::make_unique<SplatData>(
                    source->render_pose(source->means_raw(), source->rotation_raw(), source->opacity_raw()));
                result->temporal_rows = source->temporal_rows;
                result->playback_timeline = source->playback_timeline;
                result->temporal_time_range = source->temporal_time_range;
                return limit_degree(std::move(result));
            }
            auto result = std::make_unique<SplatData>(source->clone());
            if (result->has_deleted_mask() && result->visible_count() < result->size() && result->apply_deleted() == 0)
                throw std::runtime_error("Could not compact deleted rows in the temporal splat");
            if (world != glm::mat4(1.0f))
                transform(*result, world);
            return limit_degree(std::move(result));
        }

        int max_sh = 0;
        int max_active_sh = 0;
        for (const auto& [model, _] : splats) {
            max_sh = std::max(max_sh, storage_degree(*model));
            max_active_sh = std::max(max_active_sh, std::min(model->get_active_sh_degree(), storage_degree(*model)));
        }
        bool merged_antialiased = false;
        bool saw_visible_input = false;
        const auto record_antialiased = [&](const bool antialiased) {
            merged_antialiased = saw_visible_input ? (merged_antialiased && antialiased) : antialiased;
            saw_visible_input = true;
        };

        static const glm::mat4 IDENTITY{1.0f};
        const bool all_identity = std::all_of(
            splats.begin(), splats.end(),
            [](const auto& entry) { return entry.second == IDENTITY; });

        const auto clone_filtered_swizzled = [&](const lfs::core::SplatData& src)
            -> std::unique_ptr<lfs::core::SplatData> {
            if (src.has_temporal_motion())
                return mergeSplatsWithTransforms({{&src, IDENTITY}}, MergeStorageMode::Clone, sh_degree_limit);
            if (!src.has_deleted_mask()) {
                const int active_sh = src.get_active_sh_degree();
                auto result = std::make_unique<lfs::core::SplatData>(
                    src.get_max_sh_degree(),
                    src.means_raw().clone(),
                    src.sh0_raw().clone(),
                    src.shN_raw().is_valid() ? src.shN_raw().clone() : lfs::core::Tensor{},
                    src.scaling_raw().clone(),
                    src.rotation_raw().clone(),
                    src.opacity_raw().clone(),
                    src.get_scene_scale(),
                    lfs::core::SplatData::ShNLayout::Swizzled);
                result->set_active_sh_degree(
                    active_sh,
                    (src.shN_value_quantized() && src.shN_value_bounds().is_valid())
                        ? src.shN_value_bounds().clone()
                        : lfs::core::Tensor{});
                result->set_antialiased(src.is_antialiased());
                if (src.has_linear_opacity())
                    result->set_opacity_linear(src.opacity_linear_raw().clone());
                return limit_degree(std::move(result));
            }

            const auto layout_rest = static_cast<std::uint32_t>(src.max_sh_coeffs_rest());
            const bool shN_through_host = layout_rest > 0 && src.shN_raw().is_valid() && src.shN_raw().numel() > 0 &&
                                          shN_requires_float_materialize(src);
            // The host path needs the row list there anyway, so it takes no device scratch to find the rows.
            const auto deleted = shN_through_host ? src.deleted().cpu() : src.deleted();
            auto kept_rows = deleted.logical_not().nonzero();
            if (kept_rows.ndim() == 2)
                kept_rows = kept_rows.squeeze(1);
            kept_rows = kept_rows.to(lfs::core::DataType::Int32);
            const size_t visible = kept_rows.numel();
            if (visible == 0) {
                return nullptr;
            }
            const auto rows_device = src.means_raw().device();
            const auto kept_indices = kept_rows.device() == rows_device ? kept_rows : kept_rows.to(rows_device);
            const int active_sh = src.get_active_sh_degree();

            if (shN_through_host) {
                auto shN_canonical = src.shN_canonical_cpu_rows(kept_rows);
                auto shN_cpu_swizzled = lfs::core::Tensor::empty_pageable_host(
                    {lfs::core::sh_swizzled_float_count(visible, layout_rest)},
                    lfs::core::DataType::Float32);
                sh_codec(shN_canonical, shN_cpu_swizzled,
                         {.source_format = ShFormat::Canonical,
                          .destination_format = ShFormat::Float32,
                          .source_rows = visible,
                          .destination_rows = visible,
                          .count = visible,
                          .source_rest = layout_rest,
                          .destination_rest = layout_rest});
                auto shN = shN_cpu_swizzled.to(src.means_raw().device());
                auto result = std::make_unique<lfs::core::SplatData>(
                    src.get_max_sh_degree(),
                    src.means_raw().index_select(0, kept_indices).contiguous(),
                    src.sh0_raw().index_select(0, kept_indices).contiguous(),
                    std::move(shN),
                    src.scaling_raw().index_select(0, kept_indices).contiguous(),
                    src.rotation_raw().index_select(0, kept_indices).contiguous(),
                    src.opacity_raw().index_select(0, kept_indices).contiguous(),
                    src.get_scene_scale(),
                    lfs::core::SplatData::ShNLayout::Swizzled);
                result->set_active_sh_degree(active_sh);
                result->set_antialiased(src.is_antialiased());
                if (src.has_linear_opacity())
                    result->set_opacity_linear(src.opacity_linear_raw().index_select(0, kept_indices).contiguous());
                return limit_degree(std::move(result));
            }

            lfs::core::Tensor shN;
            if (layout_rest > 0 && src.shN_raw().is_valid() && src.shN_raw().numel() > 0) {
                shN = lfs::core::Tensor::zeros_direct(
                    lfs::core::TensorShape({lfs::core::sh_swizzled_float_count(visible, layout_rest)}),
                    lfs::core::sh_swizzled_float_count(visible, layout_rest),
                    lfs::core::Device::GPU);
                sh_codec(src.shN_raw(), shN,
                         {.source_format = sh_storage_format(src.shN_raw(), src.shN_value_bounds()),
                          .source_rows = size_t(src.size()),
                          .destination_rows = visible,
                          .count = visible,
                          .source_rest = layout_rest,
                          .destination_rest = layout_rest},
                         &kept_indices, src.shN_value_quantized() ? &src.shN_value_bounds() : nullptr);
            }

            auto result = std::make_unique<lfs::core::SplatData>(
                src.get_max_sh_degree(),
                src.means_raw().index_select(0, kept_indices).contiguous(),
                src.sh0_raw().index_select(0, kept_indices).contiguous(),
                std::move(shN),
                src.scaling_raw().index_select(0, kept_indices).contiguous(),
                src.rotation_raw().index_select(0, kept_indices).contiguous(),
                src.opacity_raw().index_select(0, kept_indices).contiguous(),
                src.get_scene_scale(),
                lfs::core::SplatData::ShNLayout::Swizzled);
            result->set_active_sh_degree(active_sh);
            result->set_antialiased(src.is_antialiased());
            if (src.has_linear_opacity())
                result->set_opacity_linear(src.opacity_linear_raw().index_select(0, kept_indices).contiguous());
            return limit_degree(std::move(result));
        };

        std::shared_ptr<std::vector<TemporalSplatRow>> motion;
        std::shared_ptr<TemporalPlaybackTimeline> playback;
        size_t motion_capacity = 0;
        if (temporal != splats.end()) {
            motion = std::make_shared<std::vector<TemporalSplatRow>>();
            const auto timed = std::ranges::find_if(splats, [](const auto& entry) { return entry.first->playback_timeline != nullptr; });
            if (timed != splats.end()) {
                const auto& source = *timed->first->playback_timeline;
                playback = std::make_shared<TemporalPlaybackTimeline>();
                playback->fps = source.fps;
                playback->frames = source.frames;
                playback->opacity_cutoff = source.opacity_cutoff;
            }
        }
        const auto append_playback = [&](const SplatData& piece, const size_t row_offset) {
            if (!motion)
                return;
            TemporalSplatRow still{};
            still[temporal_row::motion_tag] = 1.0;
            if (piece.temporal_rows) {
                // Materialize the static prefix only when the first animated row survives.
                if (motion->empty()) {
                    motion->reserve(motion_capacity);
                    motion->resize(row_offset, still);
                }
                motion->insert(motion->end(), piece.temporal_rows->begin(), piece.temporal_rows->end());
            } else if (!motion->empty()) {
                motion->insert(motion->end(), piece.size(), still);
            }
            if (!playback)
                return;
            if (const auto& source = piece.playback_timeline) {
                const int offset = static_cast<int>(playback->clips.size());
                playback->clips.insert(playback->clips.end(), source->clips.begin(), source->clips.end());
                for (const auto& group : source->groups)
                    playback->groups.push_back({group.rows, group.clip < 0 ? -1 : group.clip + offset});
            } else {
                playback->groups.push_back({piece.size(), -1});
            }
        };
        const auto finish_merge = [&](std::unique_ptr<SplatData> result) {
            if (result) {
                result->set_antialiased(merged_antialiased);
            }
            if (motion && !motion->empty()) {
                result->temporal_rows = std::move(motion);
                result->temporal_time_range = temporal->first->temporal_time_range;
                if (playback && !playback->clips.empty())
                    result->playback_timeline = std::move(playback);
            }
            return limit_degree(std::move(result));
        };

        if (all_identity) {
            if (splats.size() == 1) {
                const auto* const src = splats[0].first;

                if (storage_mode == MergeStorageMode::BorrowSingleIdentity && !src->has_deleted_mask()) {
                    const int active_sh = src->get_active_sh_degree();
                    auto result = std::make_unique<lfs::core::SplatData>(
                        src->get_max_sh_degree(),
                        src->means_raw(),
                        src->sh0_raw(),
                        src->shN_raw().is_valid() ? src->shN_raw() : lfs::core::Tensor{},
                        src->scaling_raw(),
                        src->rotation_raw(),
                        src->opacity_raw(),
                        src->get_scene_scale(),
                        lfs::core::SplatData::ShNLayout::Swizzled);
                    result->set_active_sh_degree(
                        active_sh,
                        (src->shN_value_quantized() && src->shN_value_bounds().is_valid())
                            ? src->shN_value_bounds()
                            : lfs::core::Tensor{});
                    result->set_antialiased(src->is_antialiased());
                    if (src->has_linear_opacity())
                        result->set_opacity_linear(src->opacity_linear_raw());
                    if (src->lod_tree) {
                        result->lod_tree =
                            std::make_unique<lfs::core::SplatLodTree>(
                                *src->lod_tree);
                    }
                    return limit_degree(std::move(result));
                }

                return clone_filtered_swizzled(*src);
            }

            size_t total_visible = 0;
            int max_active_sh_identity = 0;
            int max_storage_sh = 0;
            bool has_shN = false;
            float total_scale = 0.0f;
            const auto device = splats.front().first->means_raw().device();

            for (const auto& [model, _] : splats) {
                const size_t visible = model->has_deleted_mask()
                                           ? static_cast<size_t>(model->visible_count())
                                           : static_cast<size_t>(model->size());
                if (visible > 0) {
                    record_antialiased(model->is_antialiased());
                }
                total_visible += visible;
                total_scale += model->get_scene_scale();
                max_active_sh_identity = std::max(max_active_sh_identity, std::min(model->get_active_sh_degree(), storage_degree(*model)));
                max_storage_sh = std::max(max_storage_sh, storage_degree(*model));
                has_shN = has_shN || (storage_degree(*model) > 0 &&
                                      model->shN_raw().is_valid() && model->shN_raw().numel() > 0);
            }

            if (total_visible == 0) {
                return nullptr;
            }
            if (motion)
                motion_capacity = total_visible;

            const auto dst_layout_rest = sh_rest_coefficients_for_degree(max_storage_sh);
            lfs::core::Tensor means = lfs::core::Tensor::empty({total_visible, 3}, device);
            lfs::core::Tensor sh0 = lfs::core::Tensor::empty({total_visible, 1, 3}, device);
            lfs::core::Tensor scaling = lfs::core::Tensor::empty({total_visible, 3}, device);
            lfs::core::Tensor rotation = lfs::core::Tensor::empty({total_visible, 4}, device);
            lfs::core::Tensor opacity = lfs::core::Tensor::empty({total_visible, 1}, device);
            const bool any_linear_opacity = std::ranges::any_of(
                splats, [](const auto& entry) { return entry.first->has_linear_opacity(); });
            lfs::core::Tensor opacity_linear =
                any_linear_opacity ? lfs::core::Tensor::empty({total_visible, 1}, device)
                                   : lfs::core::Tensor{};
            lfs::core::Tensor shN = has_shN
                                        ? lfs::core::Tensor::zeros_direct(
                                              lfs::core::TensorShape({lfs::core::sh_swizzled_float_count(total_visible, dst_layout_rest)}),
                                              lfs::core::sh_swizzled_float_count(total_visible, dst_layout_rest),
                                              lfs::core::Device::GPU)
                                        : lfs::core::Tensor{};

            size_t offset = 0;
            for (const auto& [model, _] : splats) {
                auto piece = clone_filtered_swizzled(*model);
                if (!piece || piece->size() == 0) {
                    continue;
                }
                append_playback(*piece, offset);
                const size_t visible = static_cast<size_t>(piece->size());

                const auto& piece_const = *piece;
                means.slice(0, offset, offset + visible).copy_from(piece_const.means_raw());
                sh0.slice(0, offset, offset + visible).copy_from(piece_const.sh0_raw());
                scaling.slice(0, offset, offset + visible).copy_from(piece_const.scaling_raw());
                rotation.slice(0, offset, offset + visible).copy_from(piece_const.rotation_raw());
                opacity.slice(0, offset, offset + visible).copy_from(piece_const.opacity_raw());
                if (opacity_linear.is_valid()) {
                    const auto piece_lin = piece_const.has_linear_opacity()
                                               ? piece_const.opacity_linear_raw().reshape({static_cast<int>(visible), 1})
                                               : piece_const.opacity_raw().sigmoid().reshape({static_cast<int>(visible), 1});
                    opacity_linear.slice(0, offset, offset + visible).copy_from(piece_lin);
                }

                const auto src_layout_rest = static_cast<std::uint32_t>(piece->max_sh_coeffs_rest());
                if (shN.is_valid() && src_layout_rest > 0 && piece->shN_raw().is_valid() &&
                    piece->shN_raw().numel() > 0) {
                    copy_sh_coefficients(*piece, shN, offset, dst_layout_rest);
                }

                offset += visible;
            }

            auto result = std::make_unique<lfs::core::SplatData>(
                max_storage_sh,
                std::move(means),
                std::move(sh0),
                std::move(shN),
                std::move(scaling),
                std::move(rotation),
                std::move(opacity),
                total_scale / static_cast<float>(splats.size()),
                lfs::core::SplatData::ShNLayout::Swizzled);
            result->set_active_sh_degree(max_active_sh_identity);
            if (opacity_linear.is_valid())
                result->set_opacity_linear(std::move(opacity_linear));
            return finish_merge(std::move(result));
        }

        const int shN_coeffs = static_cast<int>(sh_rest_coefficients_for_degree(max_sh));
        const bool any_linear_opacity_xform = std::ranges::any_of(
            splats, [](const auto& entry) { return entry.first->has_linear_opacity(); });
        std::vector<lfs::core::Tensor> means_list, sh0_list, shN_list, scaling_list, rotation_list, opacity_list, opacity_linear_list;
        means_list.reserve(splats.size());
        sh0_list.reserve(splats.size());
        scaling_list.reserve(splats.size());
        rotation_list.reserve(splats.size());
        opacity_list.reserve(splats.size());
        if (any_linear_opacity_xform)
            opacity_linear_list.reserve(splats.size());
        if (shN_coeffs > 0)
            shN_list.reserve(splats.size());
        std::vector<Tensor> shN_bounds;
        std::vector<size_t> shN_sizes;
        if (shN_coeffs > 0)
            shN_sizes.reserve(splats.size());
        std::vector<std::uint32_t> shN_layout_rests;
        if (shN_coeffs > 0)
            shN_layout_rests.reserve(splats.size());

        float total_scale = 0.0f;
        size_t total_count = 0;
        if (motion) {
            size_t total_rows = 0;
            for (const auto& [model, _] : splats) {
                total_rows += model->has_deleted_mask() ? model->visible_count() : model->size();
            }
            motion_capacity = total_rows;
        }

        for (const auto& [model, world_transform] : splats) {
            auto transformed = clone_filtered_swizzled(*model);
            if (!transformed || transformed->size() == 0) {
                total_scale += model->get_scene_scale();
                continue;
            }
            record_antialiased(transformed->is_antialiased());

            try {
                lfs::core::transform(*transformed, world_transform);
            } catch (const std::exception& e) {
                LOG_ERROR("Failed to transform splat data while merging scene nodes: {}", e.what());
                return nullptr;
            }

            append_playback(*transformed, total_count);

            const auto& transformed_const = *transformed;
            means_list.push_back(transformed_const.means_raw().clone());
            sh0_list.push_back(transformed_const.sh0_raw().clone());
            scaling_list.push_back(transformed_const.scaling_raw().clone());
            rotation_list.push_back(transformed_const.rotation_raw().clone());
            opacity_list.push_back(transformed_const.opacity_raw().clone());
            if (any_linear_opacity_xform) {
                const int rows = static_cast<int>(transformed_const.size());
                opacity_linear_list.push_back(
                    transformed_const.has_linear_opacity()
                        ? transformed_const.opacity_linear_raw().reshape({rows, 1}).clone()
                        : transformed_const.opacity_raw().sigmoid().reshape({rows, 1}).clone());
            }

            if (shN_coeffs > 0) {
                shN_bounds.push_back(transformed->shN_value_bounds());
                shN_sizes.push_back(static_cast<size_t>(transformed->size()));
                shN_layout_rests.push_back(static_cast<std::uint32_t>(transformed->max_sh_coeffs_rest()));
                shN_list.push_back(transformed->shN_raw().is_valid()
                                       ? transformed->shN_raw().clone()
                                       : lfs::core::Tensor{});
            }

            total_count += static_cast<size_t>(transformed->size());
            total_scale += model->get_scene_scale();
        }

        if (means_list.empty() || total_count == 0) {
            return nullptr;
        }

        lfs::core::Tensor merged_shN;
        if (shN_coeffs > 0) {
            merged_shN = lfs::core::Tensor::zeros_direct(
                lfs::core::TensorShape({lfs::core::sh_swizzled_float_count(total_count, shN_coeffs)}),
                lfs::core::sh_swizzled_float_count(total_count, shN_coeffs),
                lfs::core::Device::GPU);

            size_t offset = 0;
            for (size_t i = 0; i < shN_list.size(); ++i) {
                const size_t count = shN_sizes[i];
                const auto src_layout_rest = shN_layout_rests[i];
                if (src_layout_rest > 0 && shN_list[i].is_valid() && shN_list[i].numel() > 0) {
                    sh_codec(shN_list[i], merged_shN,
                             {.source_format = sh_storage_format(shN_list[i], shN_bounds[i]),
                              .source_rows = count,
                              .destination_rows = total_count,
                              .count = count,
                              .source_rest = src_layout_rest,
                              .destination_rest = uint32_t(shN_coeffs),
                              .destination_offset = offset},
                             nullptr, shN_bounds[i].is_valid() ? &shN_bounds[i] : nullptr);
                }
                offset += count;
            }
        }

        auto result = std::make_unique<lfs::core::SplatData>(
            max_sh,
            lfs::core::Tensor::cat(means_list, 0),
            lfs::core::Tensor::cat(sh0_list, 0),
            std::move(merged_shN),
            lfs::core::Tensor::cat(scaling_list, 0),
            lfs::core::Tensor::cat(rotation_list, 0),
            lfs::core::Tensor::cat(opacity_list, 0),
            total_scale / static_cast<float>(splats.size()),
            lfs::core::SplatData::ShNLayout::Swizzled);
        result->set_active_sh_degree(max_active_sh);
        if (any_linear_opacity_xform && !opacity_linear_list.empty())
            result->set_opacity_linear(lfs::core::Tensor::cat(opacity_linear_list, 0));

        return finish_merge(std::move(result));
    }

    bool Scene::reparent(const NodeId node_id, const NodeId new_parent) {
        return reparent(node_id, new_parent, ReparentLockPolicy::Respect);
    }

    bool Scene::reparent(const NodeId node_id, const NodeId new_parent, const ReparentLockPolicy lock_policy, const size_t index,
                         const std::optional<glm::mat4> replacement_local_transform) {
        if (hasExternalPreview(node_id))
            return false;
        if (const auto* parent = getNodeById(new_parent); parent && parent->isExternalPreview())
            return false;
        auto* node = getNodeById(node_id);
        if (!node)
            return false;
        if (lock_policy == ReparentLockPolicy::Respect && static_cast<bool>(node->locked)) {
            LOG_WARN("Cannot reparent '{}': node is locked", node->name);
            return false;
        }

        if (new_parent != NULL_NODE) {
            const auto* parent = getNodeById(new_parent);
            if (!parent || !isSceneNodeParentCompatible(parent->type, node->type)) {
                LOG_WARN("Cannot reparent: destination is not a group");
                return false;
            }
            NodeId check = new_parent;
            while (check != NULL_NODE) {
                if (check == node_id) {
                    LOG_WARN("Cannot reparent: would create cycle");
                    return false;
                }
                const auto* check_node = getNodeById(check);
                if (!check_node) {
                    LOG_WARN("Cannot reparent: parent id {} does not exist", new_parent);
                    return false;
                }
                check = check_node->parent_id;
            }
        }

        if (node->parent_id == new_parent)
            return false;

        auto new_local = lock_policy == ReparentLockPolicy::PreserveForReplacement
                             ? replacement_local_transform
                             : std::nullopt;
        if (!new_local) {
            const glm::mat4 new_parent_world =
                new_parent == NULL_NODE ? glm::mat4(1.0f) : getWorldTransform(new_parent);
            new_local = finiteLocalTransform(new_parent_world, getWorldTransform(node_id));
        }
        if (!new_local) {
            LOG_WARN("Cannot reparent '{}': destination transform cannot preserve a finite world transform",
                     node->name);
            return false;
        }

        // Grow the destination list before changing the current parent.
        if (auto* parent = getNodeById(new_parent)) {
            auto& destination = parent->children;
            const auto position = std::min(index, destination.size());
            destination.insert(destination.begin() + static_cast<ptrdiff_t>(position), node_id);
        }

        if (node->parent_id != NULL_NODE) {
            if (auto* old_parent = getNodeById(node->parent_id)) {
                auto& children = old_parent->children;
                children.erase(std::remove(children.begin(), children.end(), node_id), children.end());
            }
        }

        node->parent_id = new_parent;

        // Keep the node visually in place: re-express its world pose in the new parent's frame.
        node->local_transform.set(*new_local, false);

        markTransformDirty(node_id);
        notifyMutation(MutationType::NODE_REPARENTED);
        return true;
    }

    // `index` is expressed in the destination sibling list *as it currently is* (including the
    // moving node when it is already a sibling); the self-removal adjustment is applied internally
    // so callers can pass the raw row index they computed. index < 0 appends. Root order is the
    // position among root nodes within `nodes_`, so a root move reshuffles storage and rebuilds
    // id_to_index_; combined-model/transform caches are id-keyed and refreshed via notifyMutation.
    bool Scene::moveNode(const NodeId node_id, const NodeId new_parent, const int index) {
        auto* node = getNodeById(node_id);
        if (!node)
            return false;
        if (static_cast<bool>(node->locked)) {
            LOG_WARN("Cannot move '{}': node is locked", node->name);
            return false;
        }

        if (new_parent != NULL_NODE) {
            const auto* parent = getNodeById(new_parent);
            if (!parent || !isSceneNodeParentCompatible(parent->type, node->type)) {
                LOG_WARN("Cannot move: destination is not a group");
                return false;
            }
            NodeId check = new_parent;
            while (check != NULL_NODE) {
                if (check == node_id) {
                    LOG_WARN("Cannot move: would create cycle");
                    return false;
                }
                const auto* check_node = getNodeById(check);
                if (!check_node) {
                    LOG_WARN("Cannot move: parent id {} does not exist", new_parent);
                    return false;
                }
                check = check_node->parent_id;
            }
        }

        const NodeId old_parent = node->parent_id;
        const glm::mat4 old_world = getWorldTransform(node_id);
        std::optional<glm::mat4> new_local;
        if (old_parent != new_parent) {
            const glm::mat4 new_parent_world =
                new_parent == NULL_NODE ? glm::mat4(1.0f) : getWorldTransform(new_parent);
            new_local = finiteLocalTransform(new_parent_world, old_world);
            if (!new_local) {
                LOG_WARN("Cannot move '{}': destination transform cannot preserve a finite world transform",
                         node->name);
                return false;
            }
        }

        // Keep the node visually in place across a parent change by re-expressing its world pose
        // in the new parent's frame. Pure reorders (same parent) leave the transform untouched.
        const auto preserveWorldTransform = [&] {
            node->local_transform.set(*new_local, false);
        };

        if (new_parent != NULL_NODE) {
            auto* parent = getNodeById(new_parent);
            assert(parent);
            auto& children = parent->children;

            if (old_parent == new_parent) {
                const auto existing = std::find(children.begin(), children.end(), node_id);
                assert(existing != children.end());
                const int old_index = static_cast<int>(std::distance(children.begin(), existing));
                int target = index < 0 ? static_cast<int>(children.size()) - 1 : index;
                if (target > old_index)
                    --target;
                target = std::clamp(target, 0, static_cast<int>(children.size()) - 1);
                if (target == old_index)
                    return false;
                children.erase(existing);
                children.insert(children.begin() + static_cast<ptrdiff_t>(target), node_id);
                notifyMutation(MutationType::NODE_REPARENTED);
                return true;
            }

            if (old_parent != NULL_NODE) {
                if (auto* op = getNodeById(old_parent)) {
                    auto& oc = op->children;
                    oc.erase(std::remove(oc.begin(), oc.end(), node_id), oc.end());
                }
            }
            node->parent_id = new_parent;
            const int target = std::clamp(index < 0 ? static_cast<int>(children.size()) : index,
                                          0, static_cast<int>(children.size()));
            children.insert(children.begin() + static_cast<ptrdiff_t>(target), node_id);

            preserveWorldTransform();
            markTransformDirty(node_id);
            notifyMutation(MutationType::NODE_REPARENTED);
            return true;
        }

        const bool was_root = (old_parent == NULL_NODE);
        if (old_parent != NULL_NODE) {
            if (auto* op = getNodeById(old_parent)) {
                auto& oc = op->children;
                oc.erase(std::remove(oc.begin(), oc.end(), node_id), oc.end());
            }
        }
        node->parent_id = NULL_NODE;

        const size_t src_idx = id_to_index_.at(node_id);
        std::vector<size_t> root_storage;
        size_t current_root_index = 0;
        for (size_t i = 0; i < nodes_.size(); ++i) {
            if (i == src_idx)
                continue;
            if (nodes_[i]->parent_id == NULL_NODE) {
                if (i < src_idx)
                    ++current_root_index;
                root_storage.push_back(i);
            }
        }

        int final_idx = static_cast<int>(root_storage.size());
        if (index >= 0) {
            final_idx = index;
            if (was_root && current_root_index < static_cast<size_t>(final_idx))
                --final_idx;
            final_idx = std::clamp(final_idx, 0, static_cast<int>(root_storage.size()));
        }
        if (was_root && static_cast<size_t>(final_idx) == current_root_index)
            return false;

        const size_t dest_idx = static_cast<size_t>(final_idx) >= root_storage.size()
                                    ? nodes_.size()
                                    : root_storage[static_cast<size_t>(final_idx)];

        auto ptr = std::move(nodes_[src_idx]);
        nodes_.erase(nodes_.begin() + static_cast<ptrdiff_t>(src_idx));
        size_t insert_pos = dest_idx > src_idx ? dest_idx - 1 : dest_idx;
        insert_pos = std::min(insert_pos, nodes_.size());
        nodes_.insert(nodes_.begin() + static_cast<ptrdiff_t>(insert_pos), std::move(ptr));

        for (size_t i = 0; i < nodes_.size(); ++i)
            id_to_index_[nodes_[i]->id] = i;

        if (!was_root)
            preserveWorldTransform();
        markTransformDirty(node_id);
        notifyMutation(MutationType::NODE_REPARENTED);
        return true;
    }

    const glm::mat4& Scene::getWorldTransform(const NodeId node_id) const {
        const auto* node = getNodeById(node_id);
        if (!node) {
            static const glm::mat4 IDENTITY{1.0f};
            return IDENTITY;
        }
        updateWorldTransform(*node);
        return node->world_transform;
    }

    std::vector<NodeId> Scene::getRootNodes() const {
        std::vector<NodeId> roots;
        for (const auto& node : nodes_) {
            if (node->parent_id == NULL_NODE) {
                roots.push_back(node->id);
            }
        }
        return roots;
    }

    SceneNode* Scene::getNodeById(const NodeId id) {
        const auto it = id_to_index_.find(id);
        if (it == id_to_index_.end())
            return nullptr;
        return nodes_[it->second].get();
    }

    const SceneNode* Scene::getNodeById(const NodeId id) const {
        const auto it = id_to_index_.find(id);
        if (it == id_to_index_.end())
            return nullptr;
        return nodes_[it->second].get();
    }

    SceneNode* Scene::getNodeByUuid(const Uuid& uuid) {
        return getNodeById(getNodeIdByUuid(uuid));
    }

    const SceneNode* Scene::getNodeByUuid(const Uuid& uuid) const {
        return getNodeById(getNodeIdByUuid(uuid));
    }

    NodeId Scene::getNodeIdByUuid(const Uuid& uuid) const {
        const auto it = uuid_to_id_.find(uuid);
        return it == uuid_to_id_.end() ? NULL_NODE : it->second;
    }

    Uuid Scene::getNodeUuid(const NodeId id) const {
        const auto* node = getNodeById(id);
        return node ? node->uuid : Uuid{};
    }

    const SplatData* Scene::effectiveModel(const SceneNode& node) const {
        return node.evaluated_model ? node.evaluated_model.get() : node.model.get();
    }

    const PointCloud* Scene::effectivePointCloud(const SceneNode& node) const {
        return node.evaluated_point_cloud ? node.evaluated_point_cloud.get() : node.point_cloud.get();
    }

    const MeshData* Scene::effectiveMesh(const SceneNode& node) const {
        return node.evaluated_mesh ? node.evaluated_mesh.get() : node.mesh.get();
    }

    bool Scene::hasEvaluatedPayload(const NodeId id) const {
        const auto* node = getNodeById(id);
        return node && (node->evaluated_model || node->evaluated_point_cloud || node->evaluated_mesh);
    }

    void Scene::setNodeEvaluatedPayload(const Uuid& uuid, std::shared_ptr<SplatData> model,
                                        std::shared_ptr<PointCloud> point_cloud,
                                        std::shared_ptr<MeshData> mesh) {
        setNodeEvaluatedPayload(getNodeIdByUuid(uuid), std::move(model), std::move(point_cloud),
                                std::move(mesh));
    }

    void Scene::setNodeEvaluatedPayload(const NodeId id, std::shared_ptr<SplatData> model,
                                        std::shared_ptr<PointCloud> point_cloud,
                                        std::shared_ptr<MeshData> mesh) {
        auto* node = getNodeById(id);
        if (!node)
            return;
        if (node->evaluated_model == model && node->evaluated_point_cloud == point_cloud &&
            node->evaluated_mesh == mesh)
            return;

        const auto domain = node->type == NodeType::SPLAT
                                ? std::optional{SelectionDomain::Splat}
                            : node->type == NodeType::POINTCLOUD
                                ? std::optional{SelectionDomain::PointCloud}
                                : std::nullopt;
        const size_t old_capacity = domain ? nodeSelectionCapacity(*node, *domain) : 0;
        auto slices = domain ? capturePerNodeSelectionSlices(*domain)
                             : std::unordered_map<Uuid, Tensor>{};
        node->evaluated_model = std::move(model);
        node->evaluated_point_cloud = std::move(point_cloud);
        node->evaluated_mesh = std::move(mesh);
        const size_t new_capacity = domain ? nodeSelectionCapacity(*node, *domain) : 0;
        notifyMutation(MutationType::MODEL_CHANGED);
        if (domain && old_capacity != new_capacity) {
            slices.erase(node->uuid);
            applyPerNodeSelectionSlices(*domain, slices);
        }
    }

    void Scene::clearNodeEvaluatedPayload(const Uuid& uuid) {
        clearNodeEvaluatedPayload(getNodeIdByUuid(uuid));
    }

    void Scene::clearNodeEvaluatedPayload(const NodeId id) {
        auto* node = getNodeById(id);
        if (!node || (!node->evaluated_model && !node->evaluated_point_cloud && !node->evaluated_mesh))
            return;
        const auto domain = node->type == NodeType::SPLAT
                                ? std::optional{SelectionDomain::Splat}
                            : node->type == NodeType::POINTCLOUD
                                ? std::optional{SelectionDomain::PointCloud}
                                : std::nullopt;
        const size_t old_capacity = domain ? nodeSelectionCapacity(*node, *domain) : 0;
        auto slices = domain ? capturePerNodeSelectionSlices(*domain)
                             : std::unordered_map<Uuid, Tensor>{};
        node->evaluated_model.reset();
        node->evaluated_point_cloud.reset();
        node->evaluated_mesh.reset();
        const size_t new_capacity = domain ? nodeSelectionCapacity(*node, *domain) : 0;
        notifyMutation(MutationType::MODEL_CHANGED);
        if (domain && old_capacity != new_capacity) {
            slices.erase(node->uuid);
            applyPerNodeSelectionSlices(*domain, slices);
        }
    }

    bool Scene::isNodeEffectivelyLocked(NodeId id) const {
        while (const auto* node = getNodeById(id)) {
            if (node->isExternalPreview() || static_cast<bool>(node->locked))
                return true;
            id = node->parent_id;
        }
        return false;
    }

    bool Scene::isNodeEffectivelyVisible(const NodeId id) const {
        const auto* node = getNodeById(id);
        if (!node)
            return false;

        if (!node->visible)
            return false;

        if (node->parent_id != NULL_NODE) {
            return isNodeEffectivelyVisible(node->parent_id);
        }

        return true;
    }

    void Scene::markTransformDirty(const NodeId node_id) {
        auto* node = getNodeById(node_id);
        if (!node || node->transform_dirty)
            return;

        node->transform_dirty = true;
        for (const NodeId child_id : node->children) {
            markTransformDirty(child_id);
        }
    }

    void Scene::updateWorldTransform(const SceneNode& node) const {
        if (!node.transform_dirty)
            return;

        if (node.parent_id == NULL_NODE) {
            node.world_transform = node.local_transform;
        } else {
            const auto* parent = getNodeById(node.parent_id);
            if (parent) {
                updateWorldTransform(*parent);
                node.world_transform = parent->world_transform * node.local_transform;
            } else {
                node.world_transform = node.local_transform;
            }
        }
        node.transform_dirty = false;
    }

    bool Scene::getNodeRevealBounds(const NodeId id, glm::vec3& out_min, glm::vec3& out_max) const {
        const auto* node = getNodeById(id);
        if (!node)
            return false;
        std::shared_ptr<SplatData> combined;
        const SplatData* model = effectiveModel(*node);
        size_t offset = 0;
        size_t count = model ? model->size() : 0;
        if (!model) {
            std::lock_guard lock(combined_model_mutex_);
            if (!consolidated_ || !cached_combined_)
                return false;
            for (const auto& slot : consolidated_node_slots_) {
                if (slot.id == id) {
                    combined = cached_combined_;
                    count = slot.gaussian_count;
                    break;
                }
                offset += slot.gaussian_count;
            }
            model = combined.get();
        }
        if (!model || count == 0 || offset > model->size() || count > model->size() - offset)
            return false;
        const auto generation = bounds_generation_.load(std::memory_order_acquire);
        const auto means_view = model->means_raw().slice(0, offset, offset + count);
        const auto* means = means_view.data_ptr();
        const auto deleted_version = model->deleted_mask_version();
        std::lock_guard lock(node->model_bounds_mutex_);
        auto& cached = node->reveal_bounds_cache_;
        if (!cached.valid || cached.model != model || cached.means != means ||
            cached.count != count || cached.content_generation != generation || cached.deleted_version != deleted_version) {
            cached.valid = false;
            cached.has_bounds = false;
            constexpr size_t max_samples = 8192;
            const size_t step = std::max<size_t>(1, (count + max_samples - 1) / max_samples);
            auto sampled = means_view.slice(0, 0, count, step).contiguous().cpu();
            auto values = sampled.accessor<float, 2>();
            const auto deleted = model->has_deleted_mask()
                                     ? model->deleted().slice(0, offset, offset + count, step).contiguous().cpu()
                                     : Tensor{};
            const auto* deleted_values = deleted.is_valid() ? deleted.ptr<uint8_t>() : nullptr;
            std::array<std::vector<float>, 3> columns;
            for (size_t i = 0; i < sampled.size(0); ++i) {
                if ((!deleted_values || !deleted_values[i]) &&
                    std::isfinite(values(i, 0)) && std::isfinite(values(i, 1)) && std::isfinite(values(i, 2)))
                    for (int axis = 0; axis < 3; ++axis)
                        columns[axis].push_back(values(i, axis));
            }
            if (!columns[0].empty()) {
                const size_t trim = columns[0].size() >= 100 ? columns[0].size() / 20 : 0;
                for (int axis = 0; axis < 3; ++axis) {
                    auto& column = columns[axis];
                    std::sort(column.begin(), column.end());
                    cached.min[axis] = column[trim];
                    cached.max[axis] = column[column.size() - 1 - trim];
                }
                cached.has_bounds = true;
            }
            cached.model = model;
            cached.means = means;
            cached.count = count;
            cached.content_generation = generation;
            cached.deleted_version = deleted_version;
            cached.valid = true;
        }
        if (cached.has_bounds) {
            out_min = cached.min;
            out_max = cached.max;
        }
        return cached.has_bounds;
    }

    bool Scene::getNodeBounds(const NodeId id, glm::vec3& out_min, glm::vec3& out_max) const {
        const auto* node = getNodeById(id);
        if (!node)
            return false;

        bool has_bounds = false;
        glm::vec3 total_min(std::numeric_limits<float>::max());
        glm::vec3 total_max(std::numeric_limits<float>::lowest());

        const auto expand_bounds = [&](const glm::vec3& min_b, const glm::vec3& max_b) {
            total_min = glm::min(total_min, min_b);
            total_max = glm::max(total_max, max_b);
            has_bounds = true;
        };
        if (node->collision)
            expand_bounds(node->collision->origin, node->collision->origin +
                                                       glm::vec3(node->collision->dimensions) * node->collision->settings.voxel_size);

        const auto* model = effectiveModel(*node);
        if (model && model->size() > 0) {
            const auto generation = bounds_generation_.load(std::memory_order_acquire);
            const auto* means = model->means_raw().data_ptr();
            const auto count = model->size();
            const auto deleted_version = model->deleted_mask_version();
            std::lock_guard lock(node->model_bounds_mutex_);
            auto& cached = node->model_bounds_cache_;
            if (!cached.valid || cached.model != model ||
                cached.means != means || cached.count != count ||
                cached.content_generation != generation ||
                cached.deleted_version != deleted_version) {
                cached.valid = false;
                cached.has_bounds = lfs::core::compute_bounds(*model, cached.min, cached.max);
                cached.model = model;
                cached.means = means;
                cached.count = count;
                cached.content_generation = generation;
                cached.deleted_version = deleted_version;
                cached.valid = true;
            }
            if (cached.has_bounds) {
                expand_bounds(cached.min, cached.max);
            }
        }

        const auto* point_cloud = effectivePointCloud(*node);
        if (point_cloud && point_cloud->size() > 0) {
            const auto generation = bounds_generation_.load(std::memory_order_acquire);
            const auto* const pc_ptr = point_cloud;
            const void* const means_ptr =
                point_cloud->means.is_valid() ? point_cloud->means.data_ptr() : nullptr;
            const auto count = static_cast<size_t>(point_cloud->size());
            const auto pc_rev = point_cloud->render_cache_revision;
            if (pc_rev != 0) {
                std::lock_guard lock(node->model_bounds_mutex_);
                auto& cached = node->point_cloud_bounds_cache_;
                if (!cached.valid || cached.point_cloud != pc_ptr ||
                    cached.means != means_ptr || cached.count != count ||
                    cached.content_generation != generation || cached.revision != pc_rev) {
                    cached.valid = false;
                    cached.has_bounds =
                        lfs::core::compute_bounds(*point_cloud, cached.min, cached.max, 0.0f, false);
                    cached.point_cloud = pc_ptr;
                    cached.means = means_ptr;
                    cached.count = count;
                    cached.content_generation = generation;
                    cached.revision = pc_rev;
                    cached.valid = true;
                }
                if (cached.has_bounds) {
                    expand_bounds(cached.min, cached.max);
                }
            } else {
                glm::vec3 pc_min(0.0f), pc_max(0.0f);
                if (lfs::core::compute_bounds(*point_cloud, pc_min, pc_max, 0.0f, false)) {
                    expand_bounds(pc_min, pc_max);
                }
            }
        }

        const auto* mesh = effectiveMesh(*node);
        if (mesh && mesh->vertex_count() > 0) {
            auto verts_cpu = mesh->vertices.to(Device::CPU).contiguous();
            auto acc = verts_cpu.accessor<float, 2>();
            const int64_t mesh_nv = mesh->vertex_count();
            glm::vec3 m_min(std::numeric_limits<float>::max());
            glm::vec3 m_max(std::numeric_limits<float>::lowest());
            for (int64_t i = 0; i < mesh_nv; ++i) {
                m_min.x = std::min(m_min.x, acc(i, 0));
                m_min.y = std::min(m_min.y, acc(i, 1));
                m_min.z = std::min(m_min.z, acc(i, 2));
                m_max.x = std::max(m_max.x, acc(i, 0));
                m_max.y = std::max(m_max.y, acc(i, 1));
                m_max.z = std::max(m_max.z, acc(i, 2));
            }
            expand_bounds(m_min, m_max);
        }

        if (node->type == NodeType::CROPBOX && node->cropbox) {
            expand_bounds(node->cropbox->min, node->cropbox->max);
        }

        for (const NodeId child_id : node->children) {
            const auto* child_node = getNodeById(child_id);
            if (child_node && (child_node->type == NodeType::CROPBOX || child_node->type == NodeType::ELLIPSOID ||
                               child_node->type == NodeType::CROP_POLYGON))
                continue;

            glm::vec3 child_min, child_max;
            if (getNodeBounds(child_id, child_min, child_max)) {
                const auto* child = getNodeById(child_id);
                if (child) {
                    const glm::mat4& child_transform = child->local_transform;
                    glm::vec3 corners[8] = {
                        {child_min.x, child_min.y, child_min.z},
                        {child_max.x, child_min.y, child_min.z},
                        {child_min.x, child_max.y, child_min.z},
                        {child_max.x, child_max.y, child_min.z},
                        {child_min.x, child_min.y, child_max.z},
                        {child_max.x, child_min.y, child_max.z},
                        {child_min.x, child_max.y, child_max.z},
                        {child_max.x, child_max.y, child_max.z}};
                    for (const auto& corner : corners) {
                        const glm::vec3 transformed = glm::vec3(child_transform * glm::vec4(corner, 1.0f));
                        expand_bounds(transformed, transformed);
                    }
                }
            }
        }

        if (has_bounds) {
            out_min = total_min;
            out_max = total_max;
        }
        return has_bounds;
    }

    glm::vec3 Scene::getNodeBoundsCenter(const NodeId id) const {
        glm::vec3 min_bounds, max_bounds;
        if (getNodeBounds(id, min_bounds, max_bounds)) {
            return (min_bounds + max_bounds) * 0.5f;
        }
        return glm::vec3(0.0f);
    }

    NodeId Scene::getCropForRole(const NodeId owner_id, const CropRole role, const NodeType type) const {
        const auto* owner = getNodeById(owner_id);
        if (!owner)
            return NULL_NODE;
        for (const NodeId id : owner->children) {
            const auto* child = getNodeById(id);
            if (child && child->type == type && child->cropRole() == role)
                return id;
        }
        return NULL_NODE;
    }

    NodeId Scene::getCropBoxForSplat(const NodeId splat_id) const {
        return getCropForRole(splat_id, CropRole::Primary, NodeType::CROPBOX);
    }

    NodeId Scene::getOrCreateCropBoxForSplat(const NodeId splat_id) {
        const NodeId existing = getCropBoxForSplat(splat_id);
        if (existing != NULL_NODE) {
            return existing;
        }

        const auto* node = getNodeById(splat_id);
        if (!node || (node->type != NodeType::SPLAT && node->type != NodeType::POINTCLOUD)) {
            return NULL_NODE;
        }

        const std::string cropbox_name = node->name + "_cropbox";
        return addCropBox(cropbox_name, splat_id);
    }

    CropBoxData* Scene::getCropBoxData(const NodeId cropbox_id) {
        auto* node = getNodeById(cropbox_id);
        if (!node || node->type != NodeType::CROPBOX) {
            return nullptr;
        }
        return node->cropbox.get();
    }

    const CropBoxData* Scene::getCropBoxData(const NodeId cropbox_id) const {
        const auto* node = getNodeById(cropbox_id);
        if (!node || node->type != NodeType::CROPBOX) {
            return nullptr;
        }
        return node->cropbox.get();
    }

    void Scene::setCropBoxData(const NodeId cropbox_id, const CropBoxData& data) {
        auto* node = getNodeById(cropbox_id);
        if (!node || node->type != NodeType::CROPBOX || !node->cropbox) {
            return;
        }
        // The role is the volume's identity; data updates never change it.
        const CropRole role = node->cropbox->role;
        *node->cropbox = data;
        node->cropbox->role = role;
    }

    std::vector<Scene::RenderableCropBox> Scene::getRenderableCropBoxes() const {
        std::vector<RenderableCropBox> result;

        for (const auto& node : nodes_) {
            if (node->type != NodeType::CROPBOX)
                continue;
            if (!node->cropbox)
                continue;
            const bool effectively_visible = isNodeEffectivelyVisible(node->id);
            const bool parent_effectively_visible = isNodeEffectivelyVisible(node->parent_id);
            if (!effectively_visible && !node->cropbox->enabled)
                continue;

            RenderableCropBox rcb;
            rcb.node_id = node->id;
            rcb.parent_splat_id = node->parent_id;
            rcb.parent_node_index = getVisibleNodeIndex(node->parent_id);
            rcb.data = node->cropbox.get();
            rcb.world_transform = getWorldTransform(node->id);
            rcb.local_transform = node->local_transform.get();
            rcb.effectively_visible = effectively_visible;
            rcb.parent_effectively_visible = parent_effectively_visible;
            result.push_back(rcb);
        }

        return result;
    }

    NodeId Scene::getEllipsoidForSplat(const NodeId splat_id) const {
        return getCropForRole(splat_id, CropRole::Primary, NodeType::ELLIPSOID);
    }

    EllipsoidData* Scene::getEllipsoidData(const NodeId ellipsoid_id) {
        auto* node = getNodeById(ellipsoid_id);
        if (!node || node->type != NodeType::ELLIPSOID) {
            return nullptr;
        }
        return node->ellipsoid.get();
    }

    const EllipsoidData* Scene::getEllipsoidData(const NodeId ellipsoid_id) const {
        const auto* node = getNodeById(ellipsoid_id);
        if (!node || node->type != NodeType::ELLIPSOID) {
            return nullptr;
        }
        return node->ellipsoid.get();
    }

    void Scene::setEllipsoidData(const NodeId ellipsoid_id, const EllipsoidData& data) {
        auto* node = getNodeById(ellipsoid_id);
        if (!node || node->type != NodeType::ELLIPSOID || !node->ellipsoid) {
            return;
        }
        // The role is the volume's identity; data updates never change it.
        const CropRole role = node->ellipsoid->role;
        *node->ellipsoid = data;
        node->ellipsoid->role = role;
    }

    std::vector<Scene::RenderableEllipsoid> Scene::getRenderableEllipsoids() const {
        std::vector<RenderableEllipsoid> result;

        for (const auto& node : nodes_) {
            if (node->type != NodeType::ELLIPSOID)
                continue;
            if (!node->ellipsoid)
                continue;
            const bool effectively_visible = isNodeEffectivelyVisible(node->id);
            const bool parent_effectively_visible = isNodeEffectivelyVisible(node->parent_id);
            if (!effectively_visible && !node->ellipsoid->enabled)
                continue;

            RenderableEllipsoid rel;
            rel.node_id = node->id;
            rel.parent_splat_id = node->parent_id;
            rel.parent_node_index = getVisibleNodeIndex(node->parent_id);
            rel.data = node->ellipsoid.get();
            rel.world_transform = getWorldTransform(node->id);
            rel.local_transform = node->local_transform.get();
            rel.effectively_visible = effectively_visible;
            rel.parent_effectively_visible = parent_effectively_visible;
            result.push_back(rel);
        }

        return result;
    }

    NodeId Scene::getCropPolygonForSplat(const NodeId splat_id) const {
        return getCropForRole(splat_id, CropRole::Primary, NodeType::CROP_POLYGON);
    }

    CropPolygonData* Scene::getCropPolygonData(const NodeId polygon_id) {
        auto* node = getNodeById(polygon_id);
        if (!node || node->type != NodeType::CROP_POLYGON) {
            return nullptr;
        }
        return node->crop_polygon.get();
    }

    const CropPolygonData* Scene::getCropPolygonData(const NodeId polygon_id) const {
        const auto* node = getNodeById(polygon_id);
        if (!node || node->type != NodeType::CROP_POLYGON) {
            return nullptr;
        }
        return node->crop_polygon.get();
    }

    bool Scene::setCropPolygonData(const NodeId polygon_id, const CropPolygonData& data) {
        auto* node = getNodeById(polygon_id);
        if (!node || node->type != NodeType::CROP_POLYGON || !node->crop_polygon) {
            return false;
        }
        if (!crop_polygon::isValidOutline(data.vertices) || !crop_polygon::isValidHalfDepth(data.half_depth)) {
            LOG_WARN("Rejected invalid crop polygon data for '{}'", node->name);
            return false;
        }
        const CropRole role = node->crop_polygon->role;
        *node->crop_polygon = data;
        node->crop_polygon->role = role;
        return true;
    }

    std::vector<Scene::RenderableCropPolygon> Scene::getRenderableCropPolygons() const {
        std::vector<RenderableCropPolygon> result;

        for (const auto& node : nodes_) {
            if (node->type != NodeType::CROP_POLYGON || !node->crop_polygon)
                continue;
            const bool effectively_visible = isNodeEffectivelyVisible(node->id);
            if (!effectively_visible && !node->crop_polygon->enabled)
                continue;

            result.push_back(RenderableCropPolygon{
                .node_id = node->id,
                .parent_splat_id = node->parent_id,
                .parent_node_index = getVisibleNodeIndex(node->parent_id),
                .data = node->crop_polygon.get(),
                .world_transform = getWorldTransform(node->id),
                .local_transform = node->local_transform.get(),
                .effectively_visible = effectively_visible,
                .parent_effectively_visible = isNodeEffectivelyVisible(node->parent_id),
            });
        }

        return result;
    }

    bool Scene::hasTrainingData(bool include_temporal) const {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && (include_temporal || !node->camera->capture_seconds())) {
                return true;
            }
        }
        return false;
    }

    const SceneNode* Scene::getDatasetPointCloudNode() const {
        if (initial_point_cloud_) {
            for (const auto& node : nodes_) {
                if (node->type == NodeType::POINTCLOUD && node->point_cloud == initial_point_cloud_)
                    return node.get();
            }
        }
        for (const auto& node : nodes_) {
            if (node->type != NodeType::POINTCLOUD || !node->point_cloud)
                continue;
            for (auto* parent = getNodeById(node->parent_id); parent; parent = getNodeById(parent->parent_id)) {
                if (parent->type == NodeType::DATASET)
                    return node.get();
            }
        }
        return nullptr;
    }

    void Scene::setInitialPointCloud(std::shared_ptr<lfs::core::PointCloud> point_cloud) {
        initial_point_cloud_ = std::move(point_cloud);
        point_cloud_modified_ = false;
        LOG_DEBUG("Set initial point cloud ({})", initial_point_cloud_ ? "valid" : "null");
    }

    void Scene::setSceneCenter(lfs::core::Tensor scene_center) {
        scene_center_ = std::move(scene_center);
        if (scene_center_.is_valid()) {
            auto sc_cpu = scene_center_.cpu();
            const float* ptr = sc_cpu.ptr<float>();
            LOG_DEBUG("Set scene center to [{:.3f}, {:.3f}, {:.3f}]", ptr[0], ptr[1], ptr[2]);
        } else {
            LOG_DEBUG("Set scene center (invalid/empty)");
        }
    }

    void Scene::setTrainingModelNode(const std::string& name) {
        if (name.empty()) {
            setTrainingModelNode(Uuid{});
            return;
        }

        const auto* node = getNode(name);
        if (!node) {
            LOG_ERROR("Cannot set training model node: display label '{}' does not resolve", name);
            setTrainingModelNode(Uuid{});
            return;
        }
        setTrainingModelNode(node->uuid);
    }

    void Scene::setTrainingModelNode(const NodeId id) {
        if (id == NULL_NODE) {
            setTrainingModelNode(Uuid{});
            return;
        }

        const auto* node = getNodeById(id);
        if (!node) {
            LOG_ERROR("Cannot set training model node: NodeId {} does not resolve", id);
            setTrainingModelNode(Uuid{});
            return;
        }
        setTrainingModelNode(node->uuid);
    }

    void Scene::setTrainingModelNode(const Uuid& uuid) {
        if (const auto* node = getNodeByUuid(uuid); node && node->isExternalPreview())
            return;
        if (uuid.is_nil()) {
            training_model_uuid_ = {};
            training_model_node_.clear();
            LOG_DEBUG("Cleared training model node");
            return;
        }

        const auto* node = getNodeByUuid(uuid);
        if (!node) {
            LOG_ERROR("Cannot set training model node: UUID {} does not resolve", uuid.to_string());
            training_model_uuid_ = {};
            training_model_node_.clear();
            return;
        }
        if (node->model_streamed) {
            LOG_WARN("Cannot set training model node: '{}' is a streamed model and cannot be trained", node->name);
            training_model_uuid_ = {};
            training_model_node_.clear();
            return;
        }

        training_model_uuid_ = uuid;
        training_model_node_ = node->name;
        LOG_DEBUG("Set training model node to '{}' ({})", node->name, uuid.to_string());
    }

    NodeId Scene::getTrainingModelNodeId() const {
        return training_model_uuid_.is_nil() ? NULL_NODE : getNodeIdByUuid(training_model_uuid_);
    }

    void Scene::setTrainingModel(std::unique_ptr<lfs::core::SplatData> splat_data, const std::string& name) {
        if (const NodeId existing_id = getNodeIdByName(name); existing_id != NULL_NODE) {
            const auto* existing = getNodeById(existing_id);
            if (!existing || existing->type != NodeType::SPLAT) {
                LOG_WARN("Cannot set training model '{}': existing node is not a splat", name);
                return;
            }
            replaceNodeModel(name, std::move(splat_data));
            setTrainingModelNode(existing_id);
            LOG_INFO("Replaced training model node '{}' from checkpoint", name);
            return;
        }

        const NodeId id = addSplat(name, std::move(splat_data));
        if (id == NULL_NODE)
            return;
        setTrainingModelNode(id);
        LOG_INFO("Created training model node '{}' from checkpoint", name);
    }

    void Scene::syncTrainingModelTopology(const size_t gaussian_count, const bool notify_viewport) {
        if (auto* const node = getNodeByUuid(training_model_uuid_)) {
            node->gaussian_count.store(gaussian_count, std::memory_order_release);
        }

        // Densification/pruning changes invalidate cached merged-model state and
        // per-gaussian transform indices derived from the previous topology.
        // Live training step refines pass notify_viewport=false so viewport refresh
        // stays on its scheduled training preview cadence instead of firing on every refine.
        invalidateCache(notify_viewport);
    }

    lfs::core::SplatData* Scene::getTrainingModel() {
        SceneNode* node = getNodeByUuid(training_model_uuid_);
        if (!node)
            return nullptr;
        return node->model.get();
    }

    const lfs::core::SplatData* Scene::getTrainingModel() const {
        const auto* node = getNodeByUuid(training_model_uuid_);
        if (!node)
            return nullptr;
        return node->model.get();
    }

    const lfs::core::SplatData* Scene::getEffectiveTrainingModel() const {
        const auto* node = getNodeByUuid(training_model_uuid_);
        return node ? effectiveModel(*node) : nullptr;
    }

    bool Scene::isTrainingModelEffectivelyVisible() const {
        const auto* node = getNodeByUuid(training_model_uuid_);
        return node && node->model && isNodeEffectivelyVisible(node->id);
    }

    size_t Scene::getTrainingModelGaussianCount() const {
        const auto* node = getNodeByUuid(training_model_uuid_);
        if (!node || !node->model)
            return 0;

        // Training can retain deleted slots. Read published counts only: reading
        // live tensors would race refinement and synchronize UI/status polling.
        const size_t count = node->gaussian_count.load(std::memory_order_acquire);
        return count - std::min(count, node->model->deleted_count());
    }

    size_t Scene::getVisibleGaussianCount() const {
        if (consolidated_ && !consolidated_node_slots_.empty()) {
            size_t total = 0;
            for (const auto& slot : consolidated_node_slots_) {
                const auto* node = slot.id == NULL_NODE ? nullptr : getNodeById(slot.id);
                if (node && isNodeEffectivelyVisible(node->id)) {
                    total += slot.gaussian_count;
                }
            }
            return total;
        }

        // During training, status-bar polling must not force a live-model cache
        // rebuild (that path races densify commit/trim). Prefer the topology
        // atomic published by syncTrainingModelTopology whenever a training
        // model node is registered.
        if (!training_model_node_.empty()) {
            return getTrainingModelGaussianCount();
        }

        size_t total = 0;
        for (const auto& node : nodes_) {
            const auto* model = effectiveModel(*node);
            if (node->type == NodeType::SPLAT && model && isNodeEffectivelyVisible(node->id)) {
                total += model->visible_count();
            }
        }
        return total;
    }

    std::unordered_map<NodeId, size_t> Scene::getActiveGaussianCountsByNode() const {
        std::unordered_map<NodeId, size_t> counts;
        counts.reserve(nodes_.size());

        for (const auto& node : nodes_) {
            if (node->type != NodeType::SPLAT) {
                continue;
            }

            const bool is_training_model_node = node->uuid == training_model_uuid_;
            const auto* model = effectiveModel(*node);
            size_t count = node->gaussian_count.load(std::memory_order_acquire);
            if (model) {
                count = is_training_model_node
                            ? count - std::min(count, model->deleted_count())
                            : static_cast<size_t>(model->visible_count());
            }
            counts.emplace(node->id, count);
        }

        if (!consolidated_) {
            return counts;
        }

        rebuildCacheIfNeeded();
        if (!cached_combined_ || !cached_combined_->has_deleted_mask() ||
            !cached_transform_indices_ || !cached_transform_indices_->is_valid()) {
            return counts;
        }

        const auto transform_indices_cpu = cached_transform_indices_->cpu();
        const auto deleted_cpu = cached_combined_->deleted().cpu();
        const size_t total = static_cast<size_t>(transform_indices_cpu.numel());
        if (total != static_cast<size_t>(deleted_cpu.numel())) {
            LOG_WARN("Active gaussian count map skipped: transform/deleted size mismatch ({} vs {})",
                     total, deleted_cpu.numel());
            return counts;
        }

        std::vector<size_t> slot_counts(consolidated_node_slots_.size(), 0);
        const int* transform_indices = transform_indices_cpu.ptr<int>();
        const bool* deleted = deleted_cpu.ptr<bool>();

        for (size_t i = 0; i < total; ++i) {
            const int slot = transform_indices[i];
            if (slot < 0 || static_cast<size_t>(slot) >= slot_counts.size() || deleted[i]) {
                continue;
            }
            ++slot_counts[slot];
        }

        for (size_t slot = 0; slot < consolidated_node_slots_.size(); ++slot) {
            const NodeId id = consolidated_node_slots_[slot].id;
            if (id != NULL_NODE) {
                counts[id] = slot_counts[slot];
            }
        }

        return counts;
    }

    std::shared_ptr<lfs::core::Camera> Scene::getCameraByUid(const int uid) {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid) {
                return node->camera;
            }
        }
        return nullptr;
    }

    std::shared_ptr<const lfs::core::Camera> Scene::getCameraByUid(const int uid) const {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid) {
                return node->camera;
            }
        }
        return nullptr;
    }

    std::optional<glm::mat4> Scene::getCameraSceneTransformByUid(int uid) const {
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->camera->uid() == uid) {
                return getWorldTransform(node->id);
            }
        }
        return std::nullopt;
    }

    std::vector<std::shared_ptr<lfs::core::Camera>> Scene::getAllCameras() const {
        return *getAllCamerasCached();
    }

    std::shared_ptr<const std::vector<std::shared_ptr<lfs::core::Camera>>>
    Scene::getAllCamerasCached() const {
        const std::uint64_t render_generation = render_generation_.load(std::memory_order_acquire);
        std::lock_guard lock(camera_cache_mutex_);
        if (cached_all_cameras_ &&
            cached_all_cameras_render_generation_ == render_generation &&
            cached_all_cameras_camera_list_generation_ == camera_list_generation_) {
            return cached_all_cameras_;
        }

        auto cameras = std::make_shared<std::vector<std::shared_ptr<lfs::core::Camera>>>();
        cameras->reserve(nodes_.size());
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera)
                cameras->push_back(node->camera);
        }
        cached_all_cameras_ = std::move(cameras);
        cached_all_cameras_render_generation_ = render_generation;
        cached_all_cameras_camera_list_generation_ = camera_list_generation_;
        return cached_all_cameras_;
    }

    std::vector<std::shared_ptr<lfs::core::Camera>> Scene::getActiveCameras() const {
        std::vector<std::shared_ptr<lfs::core::Camera>> result;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->training_enabled) {
                result.push_back(node->camera);
            }
        }
        return result;
    }

    bool Scene::contributesTrainingImage(const SceneNode& node, const bool training_enabled) noexcept {
        return node.type == NodeType::CAMERA && node.camera && training_enabled && node.camera->has_image();
    }

    size_t Scene::rebaseCameraAssetPaths(const std::filesystem::path& old_root,
                                         const std::filesystem::path& new_root) {
        size_t touched = 0;
        for (const auto& node : nodes_) {
            if (node->type != NodeType::CAMERA || !node->camera) {
                continue;
            }
            node->camera->rebase_asset_paths(old_root, new_root);
            syncCameraNodeAssetPaths(*node);
            ++touched;
        }
        return touched;
    }

    size_t Scene::syncCameraAssetPaths(const bool emit_mask_mutation, const bool transient) {
        size_t updated = 0;
        for (const auto& node : nodes_) {
            if (node->type != NodeType::CAMERA || !node->camera) {
                continue;
            }
            if (syncCameraNodeAssetPaths(*node)) {
                ++updated;
            }
        }
        if (updated > 0 && emit_mask_mutation) {
            notifyMutation(MutationType::CAMERA_MASK_CHANGED, transient);
        }
        return updated;
    }

    std::vector<std::string> Scene::revalidateCameraImagePresence() {
        std::vector<std::string> missing;
        bool availability_changed = false;
        for (const auto& node : nodes_) {
            if (node->type != NodeType::CAMERA || !node->camera) {
                continue;
            }
            auto& camera = *node->camera;
            const auto& image_path = camera.image_path();
            if (image_path.empty()) {
                continue;
            }
            std::error_code exists_error;
            const bool exists = lfs::core::native_fs::is_regular_file(image_path, exists_error);
            if (camera.has_image() != exists) {
                camera.set_has_image(exists);
                availability_changed = true;
            }
            if (!exists) {
                missing.push_back(camera.image_name().empty()
                                      ? path_to_utf8(image_path.filename())
                                      : camera.image_name());
            }
        }
        if (availability_changed) {
            ++camera_training_generation_;
            notifyMutation(MutationType::CAMERA_IMAGE_AVAILABILITY_CHANGED, true);
        }
        return missing;
    }

    bool Scene::setCameraImageAvailable(const NodeId camera_id, const bool available) {
        auto* const node = getNodeById(camera_id);
        if (!node || node->type != NodeType::CAMERA || !node->camera ||
            node->camera->has_image() == available) {
            return false;
        }
        node->camera->set_has_image(available);
        ++camera_training_generation_;
        notifyMutation(MutationType::CAMERA_IMAGE_AVAILABILITY_CHANGED, true);
        return true;
    }

    void Scene::setCameraImageSource(const NodeId camera_id, std::filesystem::path image_path) {
        auto* const node = getNodeById(camera_id);
        if (!node || node->type != NodeType::CAMERA || !node->camera)
            return;
        const bool available = !image_path.empty();
        const bool availability_changed = node->camera->has_image() != available;
        node->image_path = path_to_utf8(image_path);
        node->camera->set_image_source(std::move(image_path), available);
        if (availability_changed) {
            ++camera_training_generation_;
            notifyMutation(MutationType::CAMERA_IMAGE_AVAILABILITY_CHANGED, true);
        }
    }

    size_t Scene::getActiveCameraCount() const {
        size_t count = 0;
        for (const auto& node : nodes_) {
            if (node->type == NodeType::CAMERA && node->camera && node->training_enabled) {
                ++count;
            }
        }
        return count;
    }

    namespace {
        struct CameraLensViewSignature {
            CameraModelType model = CameraModelType::PINHOLE;
            int width = 0;
            int height = 0;
            float fx = 0.0f;
            float fy = 0.0f;
            float cx = 0.0f;
            float cy = 0.0f;
            std::vector<float> radial;
            std::vector<float> tangential;
            bool operator==(const CameraLensViewSignature&) const = default;
        };

        [[nodiscard]] size_t cachedCameraViewCount(
            const Camera& cam,
            const bool undistort,
            std::vector<std::pair<CameraLensViewSignature, size_t>>& lens_cache) {
            if (!undistort)
                return 1;
            const auto model = cam.camera_model_type();
            if (model == CameraModelType::EQUIRECTANGULAR)
                return static_cast<size_t>(kPanoramaViewCount);
            if (model != CameraModelType::FISHEYE && model != CameraModelType::THIN_PRISM_FISHEYE)
                return 1;
            auto copy_vec = [](const Tensor& t) {
                if (!t.is_valid() || t.numel() == 0)
                    return std::vector<float>{};
                const auto host = t.cpu().contiguous();
                return std::vector<float>(host.ptr<float>(), host.ptr<float>() + host.numel());
            };
            CameraLensViewSignature sig{};
            if (cam.is_undistort_precomputed()) {
                const auto& p = cam.undistort_params();
                sig.model = p.model_type;
                sig.width = p.src_width;
                sig.height = p.src_height;
                sig.fx = p.src_fx;
                sig.fy = p.src_fy;
                sig.cx = p.src_cx;
                sig.cy = p.src_cy;
                sig.radial.assign(p.distortion, p.distortion + std::min(p.num_distortion, 12));
            } else {
                sig.model = model;
                sig.width = cam.camera_width();
                sig.height = cam.camera_height();
                sig.fx = cam.focal_x();
                sig.fy = cam.focal_y();
                sig.cx = cam.center_x();
                sig.cy = cam.center_y();
                sig.radial = copy_vec(cam.radial_distortion());
                sig.tangential = copy_vec(cam.tangential_distortion());
            }
            for (const auto& [cached_sig, cached_views] : lens_cache) {
                if (cached_sig == sig)
                    return cached_views;
            }
            const size_t view_count = count_camera_views(cam);
            lens_cache.emplace_back(std::move(sig), view_count);
            return view_count;
        }
    } // namespace

    namespace {
        std::unordered_map<NodeId, bool> camera_training_overrides(
            const std::span<const Scene::CameraTrainingFlag> overrides) {
            std::unordered_map<NodeId, bool> result;
            result.reserve(overrides.size());
            for (const auto& override : overrides)
                result.insert_or_assign(override.camera_id, override.enabled);
            return result;
        }

        bool prospective_training_enabled(const SceneNode& node,
                                          const std::unordered_map<NodeId, bool>& overrides) {
            const auto it = overrides.find(node.id);
            return it == overrides.end() ? node.training_enabled : it->second;
        }
    } // namespace

    size_t Scene::getActiveTrainingViewCount(const bool undistort) const {
        return getProspectiveTrainingViewCount(undistort, {});
    }

    size_t Scene::getProspectiveTrainingViewCount(
        const bool undistort, const std::span<const CameraTrainingFlag> overrides) const {
        const auto mask = camera_training_overrides(overrides);
        std::vector<std::pair<CameraLensViewSignature, size_t>> lens_cache;
        size_t total_views = 0;
        for (const auto& node : nodes_) {
            if (!contributesTrainingImage(*node, prospective_training_enabled(*node, mask))) {
                continue;
            }
            total_views += cachedCameraViewCount(*node->camera, undistort, lens_cache);
        }
        return total_views;
    }

    lfs::Result<std::unordered_set<double>>
    Scene::getProspectiveTrainingCaptureTimes(
        const std::span<const CameraTrainingFlag> overrides) const {
        const auto mask = camera_training_overrides(overrides);
        std::unordered_set<double> times;
        for (const auto& node : nodes_) {
            if (!contributesTrainingImage(*node, prospective_training_enabled(*node, mask)))
                continue;
            const auto seconds = temporalObservationTime(node->camera.get());
            if (!seconds)
                return seconds.error();
            times.insert(*seconds);
        }
        return times;
    }

    Scene::CameraTrainingCounts Scene::getCameraTrainingCounts(const NodeId camera_group_id, const bool undistort) const {
        const SceneNode* const group = getNodeById(camera_group_id);
        if (!group || group->type != NodeType::CAMERA_GROUP)
            return {};

        std::vector<std::pair<CameraLensViewSignature, size_t>> lens_cache;
        CameraTrainingCounts counts;
        for (const NodeId child_id : group->children) {
            const SceneNode* const child = getNodeById(child_id);
            if (!child || child->type != NodeType::CAMERA || !child->camera)
                continue;

            const size_t views = cachedCameraViewCount(*child->camera, undistort, lens_cache);
            ++counts.total;
            counts.total_views += views;
            if (child->training_enabled) {
                ++counts.enabled;
                counts.enabled_views += views;
            }
        }
        return counts;
    }

    void Scene::setCameraTrainingEnabled(const std::string& name, bool enabled) {
        const NodeId id = getNodeIdByName(name);
        if (id == NULL_NODE)
            return;
        setCameraTrainingEnabled(id, enabled);
    }

    void Scene::setCameraTrainingEnabled(const NodeId id, const bool enabled) {
        const auto flags = getCameraTrainingToggleFlags(id, enabled);
        if (!flags.empty())
            static_cast<void>(setCameraTrainingFlags(flags));
    }

    std::vector<Scene::CameraTrainingFlag>
    Scene::getCameraTrainingToggleFlags(const NodeId camera_id, const bool enabled) const {
        const auto* const camera = getNodeById(camera_id);
        if (!camera || camera->type != NodeType::CAMERA || camera->isExternalPreview())
            return {};
        const auto* const group = getNodeById(camera->parent_id);
        const auto* const dataset = group ? getNodeById(group->parent_id) : nullptr;
        if (!camera->camera || !camera->camera->capture_seconds() || !group ||
            group->type != NodeType::CAMERA_GROUP || !dataset ||
            dataset->type != NodeType::DATASET) {
            return {{.camera_id = camera_id, .enabled = enabled}};
        }

        std::vector<CameraTrainingFlag> flags;
        flags.reserve(group->children.size());
        for (const auto child_id : group->children) {
            const auto* const child = getNodeById(child_id);
            if (child && child->type == NodeType::CAMERA)
                flags.push_back({.camera_id = child_id, .enabled = enabled});
        }
        return flags;
    }

    bool Scene::setCameraTrainingSelection(const std::unordered_set<NodeId>& enabled_camera_ids) {
        bool changed = false;
        for (const auto& candidate : nodes_) {
            auto* node = candidate.get();
            if (!node || node->type != NodeType::CAMERA || node->isExternalPreview())
                continue;
            const bool enabled = enabled_camera_ids.contains(node->id);
            if (node->training_enabled == enabled)
                continue;
            node->training_enabled = enabled;
            changed = true;
        }
        if (!changed)
            return false;
        ++camera_training_generation_;
        if (!restore_staging_)
            pending_mutations_ |= static_cast<uint32_t>(MutationType::CAMERA_TRAINING_CHANGED);
        notifyMutation(MutationType::VISIBILITY_CHANGED);
        return true;
    }

    bool Scene::setCameraGroupTrainingSelection(const NodeId camera_group_id,
                                                const std::unordered_set<NodeId>& enabled_camera_ids) {
        const auto* group = getNodeById(camera_group_id);
        if (!group || group->type != NodeType::CAMERA_GROUP || group->isExternalPreview())
            return false;
        bool changed = false;
        for (const NodeId child_id : group->children) {
            auto* child = getNodeById(child_id);
            if (!child || child->type != NodeType::CAMERA || child->training_enabled == enabled_camera_ids.contains(child_id))
                continue;
            child->training_enabled = enabled_camera_ids.contains(child_id);
            changed = true;
        }
        if (!changed)
            return false;
        ++camera_training_generation_;
        if (!restore_staging_)
            pending_mutations_ |= static_cast<uint32_t>(MutationType::CAMERA_TRAINING_CHANGED);
        notifyMutation(MutationType::VISIBILITY_CHANGED);
        return true;
    }

    std::expected<void, Scene::CameraTrainingMaskError>
    Scene::validateCameraTrainingFlags(const std::span<const CameraTrainingFlag> flags) const {
        std::unordered_set<NodeId> seen;
        seen.reserve(flags.size());
        for (const auto& flag : flags) {
            if (!seen.insert(flag.camera_id).second)
                return std::unexpected(CameraTrainingMaskError::DuplicateCamera);
            const auto* const node = getNodeById(flag.camera_id);
            if (!node || node->type != NodeType::CAMERA)
                return std::unexpected(CameraTrainingMaskError::InvalidCamera);
            if (node->isExternalPreview())
                return std::unexpected(CameraTrainingMaskError::ExternalPreview);
        }
        return {};
    }

    std::expected<bool, Scene::CameraTrainingMaskError>
    Scene::setCameraTrainingFlags(const std::span<const CameraTrainingFlag> flags) {
        if (auto valid = validateCameraTrainingFlags(flags); !valid)
            return std::unexpected(valid.error());

        bool changed = false;
        for (const auto& flag : flags) {
            auto* const node = getNodeById(flag.camera_id);
            if (node->training_enabled == flag.enabled)
                continue;
            node->training_enabled = flag.enabled;
            changed = true;
        }
        if (!changed)
            return false;
        ++camera_training_generation_;
        if (!restore_staging_)
            pending_mutations_ |= static_cast<uint32_t>(MutationType::CAMERA_TRAINING_CHANGED);
        notifyMutation(MutationType::VISIBILITY_CHANGED);
        return true;
    }

    void Scene::setAllCameraTrainingEnabled(const bool enabled) {
        std::unordered_set<NodeId> selected;
        for (const auto& candidate : nodes_) {
            auto* node = candidate.get();
            if (!node || node->type != NodeType::CAMERA || !enabled)
                continue;
            selected.insert(node->id);
        }
        static_cast<void>(setCameraTrainingSelection(selected));
    }

    void Scene::invertAllCameraTrainingEnabled() {
        std::unordered_set<NodeId> selected;
        for (const auto& candidate : nodes_) {
            auto* node = candidate.get();
            if (!node || node->type != NodeType::CAMERA)
                continue;
            if (!node->training_enabled)
                selected.insert(node->id);
        }
        static_cast<void>(setCameraTrainingSelection(selected));
    }

} // namespace lfs::core
