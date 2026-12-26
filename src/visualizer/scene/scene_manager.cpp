/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "scene/scene_manager.hpp"
#include "core/camera_lens_geometry.hpp"
#include "core/checkpoint_format.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/editor_context.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/gpu_device_runtime.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/mesh_data.hpp"
#include "core/native_fs.hpp"
#include "core/parameter_manager.hpp"
#include "core/path_utils.hpp"
#include "core/scene_merge.hpp"
#include "core/services.hpp"
#include "core/sh_value_quant.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data_transform.hpp"
#include "core/tensor_backend.hpp"
#include "geometry/bounding_box.hpp"
#include "geometry/euclidean_transform.hpp"
#include "gui/gui_manager.hpp"
#include "io/cache_image_loader.hpp"
#include "io/camera_mask_resolver.hpp"
#include "io/formats/colmap.hpp"
#include "io/loader.hpp"
#include "io/loaders/loader_utils.hpp"
#include "io/splat_path.hpp"
#include "io/temporal_export.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "operator/operator_registry.hpp"
#include "python/python_runtime.hpp"
#include "rendering/appearance_tensor_model.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/graphics_external_tensor.hpp"
#include "rendering/rendering_manager.hpp"
#include "scene/point_cloud_merge.hpp"
#include "scene/splat_tile_streamer.hpp"
#include "scene/viewer_splat_quantize.hpp"
#include "tools/unified_tool_registry.hpp"
#include "training/camera_training_notice.hpp"
#include "training/checkpoint.hpp"
#include <sstream>
#if LFS_BUILD_TRAINER
#include "lfs/training/ops/registry.hpp"
#include "training/components/ppisp.hpp"
#include "training/components/ppisp_controller_pool.hpp"
#endif
#include "core/camera_metrics.hpp"
#include "io/ppisp_file.hpp"
#include "training/components/temporal_capture.hpp"
#if LFS_BUILD_TRAINER
#include "training/trainer.hpp"
#endif
#include "core/training_manager.hpp"
#include "training/training_setup.hpp"
#include "visualizer/app_store.hpp"
#include "visualizer/gui_capabilities.hpp"
#include "visualizer/nodes/modifier_manager.hpp"
#include "visualizer/rendering/model_renderability.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer/visualizer_impl.hpp"
#include "window/graphics_context.hpp"
#include "window/window_manager.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <format>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_access.hpp>
#include <glm/gtc/quaternion.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace lfs::vis {

    namespace {
        constexpr std::string_view kSlamInMemoryLoader = "slam_in_memory";

        constexpr float DEFAULT_VOXEL_SIZE = 0.01f;

        [[nodiscard]] float computeRobustPointSpan(const core::Tensor& means) {
            if (!means.is_valid() || means.ndim() != 2 || means.shape()[1] != 3 ||
                means.shape()[0] == 0 || means.dtype() != core::DataType::Float32) {
                return 0.0f;
            }
            const size_t total = means.shape()[0];
            const size_t stride = std::max<size_t>(1, total / 4096);
            core::Tensor sampled_cpu;
            if (means.device() == core::Device::CPU && means.is_contiguous()) {
                sampled_cpu = means;
            } else if (stride > 1) {
                const size_t k = (total + stride - 1) / stride;
                std::vector<int> idx(k);
                for (size_t i = 0; i < k; ++i)
                    idx[i] = static_cast<int>(i * stride);
                const auto idx_t = core::Tensor::from_vector(idx, {k}, means.device());
                sampled_cpu = means.index_select(0, idx_t).cpu().contiguous();
            } else {
                sampled_cpu = means.cpu().contiguous();
            }
            const float* p = sampled_cpu.ptr<float>();
            const size_t n = sampled_cpu.shape()[0];
            const size_t step = (means.device() == core::Device::CPU && means.is_contiguous()) ? stride : 1;
            std::array<std::vector<float>, 3> axes;
            for (int a = 0; a < 3; ++a)
                axes[a].reserve(n / step + 1);
            for (size_t i = 0; i < n; i += step) {
                const float x = p[3 * i + 0];
                const float y = p[3 * i + 1];
                const float z = p[3 * i + 2];
                if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                    continue;
                axes[0].push_back(x);
                axes[1].push_back(y);
                axes[2].push_back(z);
            }
            if (axes[0].size() < 16)
                return 0.0f;
            glm::vec3 ext(0.0f);
            for (int a = 0; a < 3; ++a) {
                auto& v = axes[a];
                const size_t lo = (v.size() * 10) / 100;
                const size_t hi = (v.size() * 90) / 100;
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(lo), v.end());
                const float q10 = v[lo];
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(hi), v.end());
                const float q90 = v[hi];
                ext[a] = std::max(0.0f, q90 - q10);
            }
            const float len = glm::length(ext);
            return (std::isfinite(len) && len > 1e-4f) ? len : 0.0f;
        }

        [[nodiscard]] float computePointCloudVoxelSizeForSpan(const float span, const size_t num_points) {
            if (!(span > 1e-4f) || num_points == 0)
                return 0.0025f;
            const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(std::max<size_t>(num_points, 1000)));
            if (num_points >= 150000) {
                return std::clamp(0.50f * span * inv_sqrt_n, 0.0004f, 0.0040f);
            }
            return std::clamp(0.65f * span * inv_sqrt_n, 0.0008f, 0.0075f);
        }

        [[nodiscard]] float computePointCloudVoxelSizeForNode(const core::Scene& scene,
                                                              const core::NodeId node_id,
                                                              const size_t num_points) {
            float span = 0.0f;
            if (const auto* node = (node_id != core::NULL_NODE) ? scene.getNodeById(node_id) : nullptr) {
                if (node->point_cloud)
                    span = computeRobustPointSpan(node->point_cloud->means);
                else if (node->model)
                    span = computeRobustPointSpan(node->model->means());
                if (!(span > 1e-4f)) {
                    glm::vec3 bmin(0.0f), bmax(0.0f);
                    if (scene.getNodeBounds(node_id, bmin, bmax)) {
                        const float len = glm::length(bmax - bmin);
                        if (std::isfinite(len) && len > 1e-4f)
                            span = len;
                    }
                }
            }
            return computePointCloudVoxelSizeForSpan(span, num_points);
        }

        [[nodiscard]] float computeDatasetPointCloudVoxelSize(const core::Scene& scene, const size_t num_points) {
            // Use robust p10..p90 core extent rather than raw min/max AABB so distant background
            // anchors do not inflate foreground point sizes into oversized blobs.
            if (const auto* pc_node = scene.getDatasetPointCloudNode()) {
                return computePointCloudVoxelSizeForNode(scene, pc_node->id, num_points);
            }
            const auto training_id = scene.getTrainingModelNodeId();
            if (training_id != core::NULL_NODE) {
                return computePointCloudVoxelSizeForNode(scene, training_id, num_points);
            }
            return computePointCloudVoxelSizeForSpan(0.0f, num_points);
        }

        void quantizeViewerLoadedPlyShN(const std::filesystem::path& path,
                                        lfs::io::LoadResult& load_result) {
            auto* loaded = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result.data);
            if (!loaded || !*loaded) {
                return;
            }
            lfs::vis::quantizeViewerLoadedPlyShN(path, **loaded);
        }

        void clearMeshCpuCache();

        template <typename TRenderable>
        [[nodiscard]] bool containsEnabledScopedRenderableNode(const std::vector<TRenderable>& renderables,
                                                               const core::NodeId node_id) {
            return std::ranges::any_of(renderables, [node_id](const auto& item) {
                return item.node_id == node_id && item.data && item.data->enabled && item.parent_node_index >= 0;
            });
        }

        void activateCropToolShape(const char* shape, const core::CropRole role = core::CropRole::Primary) {
            if (auto* editor = services().editorOrNull()) {
                editor->setActiveOperator(cropToolIdForRole(role), "translate");
            }
            UnifiedToolRegistry::instance().setActiveTool(cropToolIdForRole(role));
            if (auto* gui = services().guiOrNull()) {
                gui->gizmo().setCropToolShape(shape);
            }
        }
        // A pre-training ROI bounds training and never removes points, whatever asks it to crop.
        [[nodiscard]] bool rejectsRoiCrop(const core::Scene& scene, const core::NodeId target_node_id) {
            const auto* target = scene.getNodeById(target_node_id);
            if (!target || !isPointCloudRoi(scene, *target))
                return false;
            LOG_WARN("'{}' is the training ROI and cannot crop the point cloud", target->name);
            return true;
        }

        // The crop role an add command edits: a selected volume's own role, else the active tool's.
        [[nodiscard]] core::CropRole requestedCropRole(const core::SceneNode& target, const core::SceneNode* owner) {
            if (const auto role = target.cropRole())
                return *role;
            return activeCropRole(owner);
        }
        [[nodiscard]] op::SceneGraphCaptureOptions sceneGraphCaptureOptions(
            const bool include_selected_nodes = true,
            const bool include_scene_context = false) {
            return op::SceneGraphCaptureOptions{
                .mode = op::SceneGraphCaptureMode::FULL,
                .include_selected_nodes = include_selected_nodes,
                .include_scene_context = include_scene_context,
                .payload_uuids = std::vector<core::Uuid>{},
            };
        }

        [[nodiscard]] std::string makeUniqueNodeName(const core::Scene& scene, const std::string& base_name) {
            std::string name = base_name;
            for (int i = 1; scene.getNode(name); ++i) {
                name = std::format("{} {}", base_name, i);
            }
            return name;
        }

        [[nodiscard]] std::string makeUniqueCounterNodeName(const core::Scene& scene,
                                                            const std::string& prefix,
                                                            int& counter) {
            std::string name;
            do {
                name = std::format("{}_{}", prefix, ++counter);
            } while (scene.getNode(name));
            return name;
        }

        [[nodiscard]] std::shared_ptr<core::MeshData> cloneMeshData(const core::MeshData& sm) {
            auto cloned = std::make_shared<core::MeshData>();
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
            return cloned;
        }

        [[nodiscard]] std::unique_ptr<lfs::core::SplatData> cloneSplatDataToCpu(
            const lfs::core::SplatData& src) {
            auto shN = src.clone_shN_storage();
            if (shN.is_valid()) {
                shN = shN.cpu();
                shN.reserve(src.shN_raw().capacity());
            }
            auto result = std::make_unique<lfs::core::SplatData>(
                src.get_max_sh_degree(),
                src.means_raw().cpu(),
                src.sh0_raw().cpu(),
                std::move(shN),
                src.scaling_raw().cpu(),
                src.rotation_raw().cpu(),
                src.opacity_raw().cpu(),
                src.get_scene_scale(),
                lfs::core::SplatData::ShNLayout::Swizzled);
            result->set_active_sh_degree(
                src.get_active_sh_degree(),
                src.shN_value_quantized() ? src.shN_value_bounds().cpu() : lfs::core::Tensor{});
            result->set_antialiased(src.is_antialiased());
            if (src.has_linear_opacity()) {
                result->set_opacity_linear(src.opacity_linear_raw().cpu());
            }
            result->temporal_rows = src.temporal_rows;
            result->temporal_time_range = src.temporal_time_range;
            result->playback_timeline = src.playback_timeline;
            return result;
        }

        [[nodiscard]] std::unique_ptr<lfs::core::SplatData> cloneSplatDataToGpu(
            const lfs::core::SplatData& src) {
            auto result = std::make_unique<lfs::core::SplatData>(
                src.get_max_sh_degree(),
                src.means_raw().gpu(),
                src.sh0_raw().gpu(),
                src.shN_raw().is_valid() ? src.shN_raw().gpu() : lfs::core::Tensor{},
                src.scaling_raw().gpu(),
                src.rotation_raw().gpu(),
                src.opacity_raw().gpu(),
                src.get_scene_scale(),
                lfs::core::SplatData::ShNLayout::Swizzled);
            result->set_active_sh_degree(
                src.get_active_sh_degree(),
                src.shN_value_quantized() ? src.shN_value_bounds().gpu() : lfs::core::Tensor{});
            result->set_antialiased(src.is_antialiased());
            if (src.has_linear_opacity()) {
                result->set_opacity_linear(src.opacity_linear_raw().gpu());
            }
            result->temporal_rows = src.temporal_rows;
            result->temporal_time_range = src.temporal_time_range;
            result->playback_timeline = src.playback_timeline;
            return result;
        }

        void publishSceneOperationToast(const std::string& message, const lfs::core::SourceSite site) {
            try {
                lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                    .error = lfs::make_error({
                        .code = lfs::ErrorCode::InvalidArgument,
                        .domain = lfs::ErrorDomain::App,
                        .user_message = message,
                        .detection = site,
                    }),
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id = lfs::OperationId::generate(),
                });
            } catch (...) {
                LOG_ERROR("Unable to publish scene operation notification: {}", message);
            }
        }

        [[nodiscard]] bool prepareSplatDataForEditMode(lfs::core::SplatData& model) {
            try {
                if (model.has_deleted_mask()) {
                    auto deleted = model.deleted().contiguous();
                    if (!deleted.is_valid()) {
                        LOG_ERROR("Failed to materialize deleted mask before edit-mode handoff");
                        return false;
                    }
                    model.deleted() = std::move(deleted);
                    model.refresh_deleted_count();
                }
                model._densification_info = lfs::core::Tensor{};
                model.detach_from_streams();
            } catch (const std::exception& e) {
                LOG_ERROR("Failed to prepare splat data for edit mode: {}", e.what());
                return false;
            }

            return true;
        }

        void pushSceneGraphHistoryEntry(SceneManager& scene_manager,
                                        std::string label,
                                        op::SceneGraphStateSnapshot before,
                                        const std::vector<std::string>& after_roots,
                                        const op::SceneGraphCaptureOptions options = sceneGraphCaptureOptions(),
                                        const std::vector<core::Uuid>& after_payload_uuids = {}) {
            auto after_options = options;
            after_options.payload_uuids = after_payload_uuids;
            auto after = op::SceneGraphPatchEntry::captureState(scene_manager, after_roots, after_options);
            op::undoHistory().push(
                std::make_unique<op::SceneGraphPatchEntry>(scene_manager, std::move(label),
                                                           std::move(before), std::move(after)));
        }

        void pushSceneGraphHistoryEntryByIds(SceneManager& scene_manager,
                                             std::string label,
                                             op::SceneGraphStateSnapshot before,
                                             const std::vector<core::NodeId>& after_roots,
                                             const op::SceneGraphCaptureOptions options = sceneGraphCaptureOptions(),
                                             const std::vector<core::Uuid>& after_payload_uuids = {}) {
            auto after_options = options;
            after_options.payload_uuids = after_payload_uuids;
            auto after = op::SceneGraphPatchEntry::captureStateByIds(scene_manager, after_roots, after_options);
            op::undoHistory().push(
                std::make_unique<op::SceneGraphPatchEntry>(scene_manager, std::move(label),
                                                           std::move(before), std::move(after)));
        }

        [[nodiscard]] bool isSequenceFrame(const core::Scene& scene, const core::NodeId id) {
            const auto* node = scene.getNodeById(id);
            const auto* parent = node ? scene.getNodeById(node->parent_id) : nullptr;
            return node && node->type == core::NodeType::SPLAT &&
                   parent && parent->type == core::NodeType::PLY_SEQUENCE;
        }

        bool registerDuplicatedPlyClips(gui::SequencerUIManager& sequencer, const std::vector<PlySequenceClip>& clips) {
            size_t registered = 0;
            try {
                for (; registered < clips.size(); ++registered) {
                    if (!sequencer.restoreAppendedPlyClip(clips[registered]))
                        break;
                }
            } catch (...) {
                for (size_t i = 0; i < registered; ++i)
                    sequencer.removeAppendedPlyClip(clips[i].node_uuid);
                throw;
            }
            if (registered == clips.size())
                return true;
            for (size_t i = 0; i < registered; ++i)
                sequencer.removeAppendedPlyClip(clips[i].node_uuid);
            return false;
        }

        class DuplicatePlySequenceEntry final : public op::SceneGraphPatchEntry {
        public:
            DuplicatePlySequenceEntry(SceneManager& scene,
                                      op::SceneGraphStateSnapshot before,
                                      op::SceneGraphStateSnapshot after,
                                      std::vector<PlySequenceClip> clips)
                : SceneGraphPatchEntry(scene, "Duplicate Node", std::move(before), std::move(after)),
                  scene_(scene),
                  clips_(std::move(clips)) {
                clip_bytes_ = clips_.capacity() * sizeof(PlySequenceClip);
                const auto string_bytes = [](const auto& value) {
                    return value.capacity() * sizeof(typename std::decay_t<decltype(value)>::value_type);
                };
                for (const auto& clip : clips_) {
                    clip_bytes_ += string_bytes(clip.directory.native()) + string_bytes(clip.node_name);
                    clip_bytes_ += clip.frames.capacity() * sizeof(PlySequenceFrame);
                    for (const auto& frame : clip.frames)
                        clip_bytes_ += string_bytes(frame.path.native()) + string_bytes(frame.node_name);
                }
            }

            void undo() override {
                auto& sequencer = requireSequencer();
                SceneGraphPatchEntry::undo();
                unregisterClips(sequencer);
            }

            void redo() override {
                auto& sequencer = requireSequencer();
                if (!registerDuplicatedPlyClips(sequencer, clips_))
                    throw op::HistoryCorruptionError("Could not restore duplicated PLY playback sources");
                try {
                    SceneGraphPatchEntry::redo();
                } catch (...) {
                    unregisterClips(sequencer);
                    throw;
                }
            }

            [[nodiscard]] size_t estimatedBytes() const override {
                return SceneGraphPatchEntry::estimatedBytes() + clip_bytes_;
            }

            [[nodiscard]] op::UndoMemoryBreakdown memoryBreakdown() const override {
                auto memory = SceneGraphPatchEntry::memoryBreakdown();
                memory.cpu_bytes += clip_bytes_;
                return memory;
            }

        private:
            gui::SequencerUIManager& requireSequencer() const {
                auto* gui = services().sceneOrNull() == &scene_ ? services().guiOrNull() : nullptr;
                if (!gui)
                    throw op::HistoryStaleEntryError("The duplicated PLY sequences no longer have a player");
                return gui->sequencerUI();
            }

            void unregisterClips(gui::SequencerUIManager& sequencer) const {
                for (const auto& clip : clips_)
                    sequencer.removeAppendedPlyClip(clip.node_uuid);
            }

            SceneManager& scene_;
            std::vector<PlySequenceClip> clips_;
            size_t clip_bytes_ = 0;
        };

        // Keep exact resident values on the CPU: reflecting again is not an
        // inverse in floating point, and quantized SH must retain its codes/bounds.
        class MirrorUndoEntry final : public op::UndoEntry {
        public:
            explicit MirrorUndoEntry(core::Scene& scene) : scene_(scene) {}

            void captureBefore(const core::SceneNode& node) {
                states_.push_back(capture(node));
            }

            void undo() override { apply(); }
            void redo() override { apply(); }
            [[nodiscard]] std::string name() const override { return "Mirror"; }
            [[nodiscard]] DirtyMask dirtyFlags() const override { return DirtyFlag::SPLATS; }
            [[nodiscard]] size_t estimatedBytes() const override {
                size_t bytes = 0;
                for (const auto& state : states_) {
                    if (state.motion)
                        bytes += state.motion->size() * sizeof(core::TemporalSplatRow);
                    for (const auto& field : state.fields)
                        bytes += field.is_valid() ? field.bytes() : 0;
                }
                return bytes;
            }

        private:
            struct State {
                core::Uuid uuid;
                size_t count;
                int degree;
                bool payload_diverged;
                bool point_cloud_source = false;
                std::array<core::Tensor, 4> fields;
                std::array<size_t, 4> capacities;
                std::shared_ptr<const std::vector<core::TemporalSplatRow>> motion;
            };

            static auto fields(core::SplatData& model) {
                return std::array<core::Tensor*, 4>{&model.means_raw(), &model.rotation_raw(),
                                                    &model.shN_raw(), &model.shN_value_bounds()};
            }

            static State capture(const core::SceneNode& node) {
                State state{.uuid = node.uuid,
                            .count = static_cast<size_t>(node.model->size()),
                            .degree = node.model->get_max_sh_degree(),
                            .payload_diverged = node.payload_diverged,
                            .point_cloud_source = node.point_cloud_source,
                            .fields = {},
                            .capacities = {},
                            .motion = node.model->temporal_rows};
                const auto tensors = fields(*node.model);
                for (size_t i = 0; i < tensors.size(); ++i) {
                    if (tensors[i]->is_valid()) {
                        state.fields[i] = tensors[i]->to_pageable_host();
                        state.capacities[i] = tensors[i]->capacity();
                    }
                }
                return state;
            }

            void apply() {
                // Validate all targets before changing any node. UUIDs survive rename.
                for (const auto& state : states_) {
                    const auto* node = scene_.getNodeByUuid(state.uuid);
                    if (!node || !node->model || static_cast<size_t>(node->model->size()) != state.count ||
                        node->model->get_max_sh_degree() != state.degree)
                        throw op::HistoryStaleEntryError("Mirror target topology changed");
                }
                std::vector<State> current;
                current.reserve(states_.size());
                for (const auto& state : states_)
                    current.push_back(capture(*scene_.getNodeByUuid(state.uuid)));

                static constexpr std::array<const char*, 4> NAMES{
                    "SplatData.means", "SplatData.rotation", "SplatData.shN", "SplatData.shN_value_bounds"};
                try {
                    for (const auto& state : states_) {
                        auto& node = *scene_.getNodeByUuid(state.uuid);
                        auto& model = *node.model;
                        const auto targets = fields(model);
                        for (size_t i = 0; i < targets.size(); ++i) {
                            auto& target = *targets[i];
                            const auto& saved = state.fields[i];
                            if (!saved.is_valid()) {
                                target = {};
                                continue;
                            }
                            if (!target.is_valid() || target.shape() != saved.shape() || target.dtype() != saved.dtype()) {
                                target = model.allocate_named_param(saved.shape(), state.capacities[i], saved.dtype(), NAMES[i]);
                            }
                            target.copy_from(saved);
                        }
                        model.temporal_rows = state.motion;
                        node.payload_diverged = state.payload_diverged;
                        node.point_cloud_source = state.point_cloud_source;
                    }
                } catch (...) {
                    // Nodes restored before the failure hold changed Gaussians.
                    scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
                    throw;
                }
                states_ = std::move(current);
                scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
            }

            core::Scene& scene_;
            std::vector<State> states_;
        };

        void retireSplatModelAsync(std::shared_ptr<const core::SplatData> model) {
            if (!model) {
                return;
            }
            try {
                std::thread([retired = std::move(model)]() mutable {
                    retired.reset();
                    core::Tensor::trim_memory_pool();
                }).detach();
            } catch (const std::exception& e) {
                LOG_WARN("Failed to start asynchronous splat retirement: {}", e.what());
                model.reset();
                core::Tensor::trim_memory_pool();
            }
        }

        void retireSplatModelsAsync(
            std::vector<std::pair<core::Uuid, std::unique_ptr<core::SplatData>>> models) {
            if (models.empty()) {
                return;
            }
            try {
                std::thread([retired = std::move(models)]() mutable {
                    retired.clear();
                    core::Tensor::trim_memory_pool();
                }).detach();
            } catch (const std::exception& e) {
                LOG_WARN("Failed to start asynchronous splat retirement: {}", e.what());
                models.clear();
                core::Tensor::trim_memory_pool();
            }
        }

        bool attachDetachedSplatModel(op::SceneGraphNodeSnapshot& snapshot,
                                      const core::Uuid& uuid,
                                      std::unique_ptr<core::SplatData>& model) {
            if (snapshot.uuid == uuid) {
                snapshot.model.reset();
                snapshot.shared_model = std::shared_ptr<const core::SplatData>(std::move(model));
                return true;
            }
            for (auto& child : snapshot.children) {
                if (attachDetachedSplatModel(child, uuid, model)) {
                    return true;
                }
            }
            return false;
        }

        void attachDetachedSplatModels(
            op::SceneGraphStateSnapshot& snapshot,
            std::vector<std::pair<core::Uuid, std::unique_ptr<core::SplatData>>>& models) {
            for (auto& [uuid, model] : models) {
                if (!model) {
                    continue;
                }
                for (auto& root : snapshot.roots) {
                    if (attachDetachedSplatModel(root, uuid, model)) {
                        break;
                    }
                }
            }
        }

        [[nodiscard]] const char* sceneNodeUiType(const core::NodeType type) {
            switch (type) {
            case core::NodeType::SPLAT:
                return "PLY";
            case core::NodeType::POINTCLOUD:
                return "PointCloud";
            case core::NodeType::GROUP:
                return "Group";
            case core::NodeType::PLY_SEQUENCE:
                return "Sequence";
            case core::NodeType::DATASET:
                return "Dataset";
            case core::NodeType::CAMERA_GROUP:
                return "CameraGroup";
            case core::NodeType::CAMERA:
                return "Camera";
            case core::NodeType::MESH:
                return "Mesh";
            case core::NodeType::COLLISION:
                return "Collision";
            case core::NodeType::CROPBOX:
                return "CropBox";
            case core::NodeType::ELLIPSOID:
                return "Ellipsoid";
            case core::NodeType::CROP_POLYGON:
                return "CropPolygon";
            case core::NodeType::IMAGE_GROUP:
                return "ImageGroup";
            case core::NodeType::IMAGE:
                return "Image";
            case core::NodeType::KEYFRAME_GROUP:
                return "KEYFRAME_GROUP";
            case core::NodeType::KEYFRAME:
                return "KEYFRAME";
            }
            return "Unknown";
        }

        [[nodiscard]] bool isContainerNodeType(const core::NodeType type) {
            return type == core::NodeType::GROUP ||
                   type == core::NodeType::PLY_SEQUENCE ||
                   type == core::NodeType::DATASET ||
                   type == core::NodeType::CAMERA_GROUP ||
                   type == core::NodeType::IMAGE_GROUP ||
                   type == core::NodeType::KEYFRAME_GROUP;
        }

        [[nodiscard]] const core::SceneNode* firstLockedNode(
            const core::Scene& scene,
            const core::NodeId root_id) {
            std::vector<core::NodeId> pending{root_id};
            while (!pending.empty()) {
                const core::NodeId id = pending.back();
                pending.pop_back();
                const auto* node = scene.getNodeById(id);
                if (!node)
                    continue;
                if (static_cast<bool>(node->locked))
                    return node;
                pending.insert(pending.end(), node->children.begin(), node->children.end());
            }
            return nullptr;
        }

        void collectSubtreeUuids(const core::Scene& scene,
                                 const core::NodeId root_id,
                                 std::vector<core::Uuid>& result) {
            const auto* node = scene.getNodeById(root_id);
            if (!node) {
                return;
            }
            result.push_back(node->uuid);
            for (const auto child_id : node->children) {
                collectSubtreeUuids(scene, child_id, result);
            }
        }

        [[nodiscard]] bool subtreeHasCamera(const core::Scene& scene, const core::NodeId root_id) {
            const auto* node = scene.getNodeById(root_id);
            return node && (node->type == core::NodeType::CAMERA ||
                            std::ranges::any_of(node->children, [&](const core::NodeId child_id) {
                                return subtreeHasCamera(scene, child_id);
                            }));
        }

        class SplatCropHistory {
        public:
            SplatCropHistory(SceneManager& manager, const char* label, std::vector<core::NodeId> targets)
                : manager_(manager), label_(label), targets_(std::move(targets)) {
                if (std::ranges::any_of(targets_, [&](auto id) { return isSequenceFrame(manager_.getScene(), id); })) {
                    // A clean frame can be evicted after Undo. Keep its payload for Redo.
                    before_ = op::SceneGraphPatchEntry::captureStateByIds(manager_, targets_, options_);
                } else {
                    masks_ = std::make_unique<op::SceneSnapshot>(manager_, label_);
                    masks_->captureTopology();
                }
            }

            void finish(const bool changed) {
                if (masks_) {
                    masks_->captureAfter();
                    op::pushSceneSnapshotIfChanged(std::move(masks_));
                } else if (changed) {
                    auto after_options = options_;
                    auto& child_payloads = after_options.payload_uuids.emplace();
                    const auto& scene = manager_.getScene();
                    for (const auto& root : before_.roots) {
                        if (const auto* node = scene.getNodeByUuid(root.uuid)) {
                            for (const auto child : node->children)
                                collectSubtreeUuids(scene, child, child_payloads);
                        }
                    }
                    auto after = op::SceneGraphPatchEntry::captureStateByIds(manager_, targets_, after_options);
                    for (auto& root : after.roots) {
                        const auto original = std::ranges::find(before_.roots, root.uuid, &op::SceneGraphNodeSnapshot::uuid);
                        const auto* node = scene.getNodeByUuid(root.uuid);
                        if (original == before_.roots.end() || !original->shared_model || !node || !node->model)
                            continue;

                        root.shared_model = original->shared_model;
                        root.payload_device = original->payload_device;
                        root.payload_hydration = node->payload_hydration;
                        root.deleted_mask_override = node->model->has_deleted_mask()
                                                         ? node->model->deleted().to(core::Device::CPU)
                                                         : core::Tensor{};
                    }
                    op::undoHistory().push(std::make_unique<op::SceneGraphPatchEntry>(
                        manager_, label_, std::move(before_), std::move(after)));
                }
            }

        private:
            static constexpr op::SceneGraphCaptureOptions options_{
                .mode = op::SceneGraphCaptureMode::FULL,
                .include_selected_nodes = false,
                .include_scene_context = false,
                .scoped_topology = true,
                .preserve_stream_frame_visibility = true,
                .capture_splat_payload_on_cpu = true,
            };
            SceneManager& manager_;
            const char* label_;
            std::vector<core::NodeId> targets_;
            op::SceneGraphStateSnapshot before_;
            std::unique_ptr<op::SceneSnapshot> masks_;
        };

        // Transient nodes are not part of the document, so removing a subtree
        // of nothing but transient nodes leaves nothing to undo.
        [[nodiscard]] bool isTransientSubtree(const core::Scene& scene, const core::NodeId root_id) {
            std::vector<core::Uuid> uuids;
            collectSubtreeUuids(scene, root_id, uuids);
            return !uuids.empty() && std::ranges::all_of(uuids, [&](const core::Uuid& uuid) {
                const auto* node = scene.getNodeByUuid(uuid);
                return node && node->transient;
            });
        }

        [[nodiscard]] SelectionMode selectionModeFromString(const std::string& mode) {
            if (mode == "add") {
                return SelectionMode::Add;
            }
            if (mode == "remove") {
                return SelectionMode::Remove;
            }
            if (mode == "intersect") {
                return SelectionMode::Intersect;
            }
            return SelectionMode::Replace;
        }

        void pushSceneGraphMetadataHistoryEntry(
            SceneManager& scene_manager,
            std::string label,
            const std::vector<op::SceneGraphNodeMetadataSnapshot>& before,
            const std::vector<op::SceneGraphNodeMetadataSnapshot>& after) {
            std::vector<op::SceneGraphNodeMetadataDiff> diffs;
            const size_t count = std::min(before.size(), after.size());
            diffs.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                // Transient nodes are not part of the document: editing one leaves nothing to undo.
                if (const auto* node = scene_manager.getScene().getNodeByUuid(after[i].uuid);
                    node && node->transient) {
                    continue;
                }
                diffs.push_back(op::SceneGraphNodeMetadataDiff{
                    .before = before[i],
                    .after = after[i],
                });
            }
            if (!diffs.empty()) {
                op::undoHistory().push(
                    std::make_unique<op::SceneGraphMetadataEntry>(scene_manager, std::move(label), std::move(diffs)));
            }
        }

        [[nodiscard]] std::vector<const core::SceneNode*> collectVisiblePointCloudNodes(const core::Scene& scene) {
            std::vector<const core::SceneNode*> visible_nodes;
            for (const auto* node : scene.getNodes()) {
                if (!node || node->type != core::NodeType::POINTCLOUD || !scene.effectivePointCloud(*node)) {
                    continue;
                }
                if (!scene.isNodeEffectivelyVisible(node->id)) {
                    continue;
                }
                visible_nodes.push_back(node);
            }
            return visible_nodes;
        }

        [[nodiscard]] std::vector<const core::SceneNode*> collectPointCloudNodes(const core::Scene& scene) {
            std::vector<const core::SceneNode*> nodes;
            for (const auto* node : scene.getNodes()) {
                if (node && node->type == core::NodeType::POINTCLOUD && scene.effectivePointCloud(*node)) {
                    nodes.push_back(node);
                }
            }
            return nodes;
        }

        [[nodiscard]] size_t visiblePointCloudPointCount(const core::Scene& scene) {
            size_t point_count = 0;
            for (const auto* node : collectVisiblePointCloudNodes(scene)) {
                point_count += static_cast<size_t>(scene.effectivePointCloud(*node)->size());
            }
            return point_count;
        }

        bool prepareDatasetMaskDefault(const core::Scene& scene, core::param::TrainingParameters& params,
                                       ParameterManager* manager) {
            if (params.overrides.has_optimization_key("mask_mode") ||
                params.optimization.mask_mode != core::param::MaskMode::None ||
                !std::ranges::any_of(scene.getAllCameras(), [](const auto& camera) {
                    return detail::camera_has_training_mask(camera);
                }) ||
                (manager && !manager->applyDatasetMaskDefault(true, /*preview=*/true)))
                return false;
            // The caller's settings can differ from the manager's; keep a combination that only trains without masks.
            auto proposed = params.optimization;
            proposed.mask_mode = core::param::MaskMode::Ignore;
            if (const auto error = proposed.validate(); !error.empty()) {
                LOG_DEBUG("Dataset mask default blocked by parameter validation: {}", error);
                return false;
            }
            params.optimization = std::move(proposed);
            return true;
        }

        // Masks that came with the images, unlike the static ones in dataset.camera_masks.
        struct ImageMasks {
            bool file = false;
            bool alpha = false;
        };
        ImageMasks findImageMasks(const core::Scene& scene) {
            ImageMasks found;
            for (const auto& camera : scene.getAllCameras()) {
                if (!camera)
                    continue;
                found.file |= !camera->mask_path().empty() || camera->has_in_memory_mask();
                found.alpha |= camera->has_alpha();
            }
            return found;
        }

        [[nodiscard]] std::shared_ptr<core::PointCloud> buildMergedVisiblePointCloud(
            const core::Scene& scene,
            const std::vector<const core::SceneNode*>& visible_nodes) {
            size_t total_points = 0;
            for (const auto* node : visible_nodes) {
                total_points += static_cast<size_t>(scene.effectivePointCloud(*node)->size());
            }

            std::vector<float> merged_means;
            std::vector<float> merged_colors;
            merged_means.reserve(total_points * 3);
            merged_colors.reserve(total_points * 3);

            for (const auto* node : visible_nodes) {
                const auto& point_cloud = *scene.effectivePointCloud(*node);
                const glm::mat4 world_transform = scene.getWorldTransform(node->id);
                const auto means = transformPointsToWorld(point_cloud.means, world_transform).to_vector();
                const auto colors = pointColorsAsFloat(point_cloud.colors).to_vector();
                merged_means.insert(merged_means.end(), means.begin(), means.end());
                merged_colors.insert(merged_colors.end(), colors.begin(), colors.end());
            }

            auto merged = std::make_shared<core::PointCloud>();
            if (total_points == 0) {
                merged->means = core::Tensor::zeros(
                    {size_t{0}, size_t{3}},
                    core::Device::CPU,
                    core::DataType::Float32);
                merged->colors = core::Tensor::zeros(
                    {size_t{0}, size_t{3}},
                    core::Device::CPU,
                    core::DataType::Float32);
            } else {
                merged->means = core::Tensor::from_vector(
                    merged_means,
                    {total_points, size_t{3}},
                    core::Device::CPU);
                merged->colors = core::Tensor::from_vector(
                    merged_colors,
                    {total_points, size_t{3}},
                    core::Device::CPU);
            }
            if (!visible_nodes.empty())
                merged->attribute_names = scene.effectivePointCloud(*visible_nodes.front())->attribute_names;
            return merged;
        }

    } // namespace

    using namespace lfs::core::events;

    SceneManager::SceneManager() {
        modifier_manager_ = std::make_unique<ModifierManager>(*this);
        scene_.setRenderInvalidationCallback([] {
            if (auto* rendering = services().renderingOrNull())
                rendering->markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY,
                                     FrameReason::SceneChange, "scene_cache");
        });
        scene_.setTransformInvalidationCallback([] {
            if (auto* rendering = services().renderingOrNull())
                rendering->markDirty(DirtyFlag::MESH | DirtyFlag::OVERLAY,
                                     FrameReason::SceneChange, "scene_transform");
        });
        core::prop::set_undo_callback(
            [](const std::string& property_path,
               const std::any& old_value,
               const std::any& new_value,
               std::function<void(const std::any&)> applier) {
                auto* const scene_manager =
                    services().sceneOrNull();
                if (!scene_manager) {
                    return;
                }
                op::undoHistory().push(std::make_unique<op::PropertyChangeUndoEntry>(
                    property_path,
                    old_value,
                    new_value,
                    std::move(applier),
                    scene_manager));
            });
        setupEventHandlers();
        python::set_application_scene(&scene_);
        LOG_DEBUG("SceneManager initialized");
    }
    SceneManager::~SceneManager() {
        event_handlers_ = lfs::event::ScopedHandler{};
        if (python::get_application_scene() == &scene_)
            python::set_application_scene(nullptr);
        if (consolidated_compaction_thread_.joinable()) {
            consolidated_compaction_thread_.request_stop();
            consolidated_compaction_thread_.join();
        }
        // Tile workers may still be decoding or merging; they must be gone before the
        // GPU backend shuts down.
        tile_streamers_.clear();
        wait_for_retired_tile_workers();
        clearMeshCpuCache();
    }

    void SceneManager::updateTileStreams(const TileStreamCamera& camera, const std::function<void()>& wake) {
        // A detached streamed node keeps its path; when undo brings its node back (same
        // uuid), streaming restarts from the file instead of leaving the restored cut editable.
        std::vector<std::pair<core::Uuid, std::shared_ptr<const io::SplatTileSource>>> reattach;
        std::vector<core::Uuid> unreadable;
        for (const auto& [uuid, path] : tile_stream_paths_) {
            if (tile_streamers_.contains(uuid))
                continue;
            const auto* const node = scene_.getNodeByUuid(uuid);
            if (!node || node->type != core::NodeType::SPLAT || !node->model)
                continue;
            if (auto source = io::open_splat_tile_source(path)) {
                reattach.emplace_back(uuid, std::move(*source));
            } else {
                LOG_WARN("Tile streaming: cannot resume streaming '{}': {}", node->name,
                         lfs::format_for_developer(source.error()));
                unreadable.push_back(uuid);
            }
        }
        for (const auto& uuid : unreadable)
            tile_stream_paths_.erase(uuid);
        for (auto& [uuid, source] : reattach)
            attachTileStream(uuid, std::move(source), tile_stream_paths_.at(uuid));

        for (auto it = tile_streamers_.begin(); it != tile_streamers_.end();) {
            auto* const node = scene_.getNodeByUuid(it->first);
            if (!node || !node->model || node->model.get() != tile_stream_models_[it->first]) {
                // Removed, or its model was replaced (undo, project reopen): stop streaming into it
                // and free its tiles. The path stays so a restored node resumes streaming.
                if (node)
                    node->model_streamed = false;
                tile_stream_models_.erase(it->first);
                it = tile_streamers_.erase(it);
                continue;
            }
            ++it;
        }

        // The cache size is one budget for all streamed nodes, not one per node.
        auto settings = tile_stream_settings_;
        if (tile_streamers_.size() > 1)
            settings.cache_fraction /= static_cast<float>(tile_streamers_.size());
        for (auto it = tile_streamers_.begin(); it != tile_streamers_.end(); ++it) {
            auto* const node = scene_.getNodeByUuid(it->first);
            // The viewport camera lives in visualizer world axes; model data in dataset axes.
            const glm::mat4 model_to_world =
                lfs::rendering::dataWorldTransformToVisualizerWorld(scene_.getWorldTransform(node->id));
            io::SplatTileView tile_view{.camera = glm::vec3(glm::inverse(camera.view * model_to_world)[3]),
                                        .max_sse = settings.max_sse,
                                        .lod_base_distance = settings.lod_base_distance,
                                        .lod_multiplier = settings.lod_multiplier};
            if (camera.equirectangular) {
                // The image spans 180 degrees vertically and sees every direction: no culling.
                tile_view.sse_per_error = camera.viewport_height / glm::pi<float>();
            } else if (camera.orthographic) {
                // Pixels per local unit: world zoom times the node's largest scale.
                const float node_scale = std::max({glm::length(glm::vec3(model_to_world[0])),
                                                   glm::length(glm::vec3(model_to_world[1])),
                                                   glm::length(glm::vec3(model_to_world[2]))});
                tile_view.sse_per_error = camera.ortho_scale * node_scale;
                tile_view.orthographic = true;
            } else {
                tile_view.sse_per_error = camera.viewport_height / (2.0f * std::tan(camera.vfov_radians * 0.5f));
            }
            if (settings.cull && camera.cull && !camera.equirectangular) {
                // Gribb-Hartmann side planes of the actual projection. Perspective side planes
                // meet at the camera, so they also cull behind it; orthographic ones are
                // parallel, so the near plane does that.
                const glm::mat4 clip = camera.projection * camera.view * model_to_world;
                const auto plane = [&](const glm::vec4& p) { return p / glm::length(glm::vec3(p)); };
                for (int i = 0; i < 4; ++i) {
                    const glm::vec4 row = glm::row(clip, i / 2);
                    tile_view.planes[i] = plane(glm::row(clip, 3) + (i % 2 ? -row : row));
                }
                if (camera.orthographic)
                    tile_view.planes[4] = plane(glm::row(clip, 3) + glm::row(clip, 2));
            }
            if (auto model = it->second->update(tile_view, settings, wake)) {
                LOG_DEBUG("Tile streaming: '{}' now shows {} splats", node->name, model->size());
                tile_stream_models_[it->first] = model.get();
                auto previous = scene_.swapNodeModel(node->name, std::move(model));
                previous.reset();
                // Selection indices span every node's splats; the swap shifts them.
                if (scene_.hasSelection())
                    scene_.clearSelection();
            }
        }
    }

    void SceneManager::attachTileStream(const core::Uuid& node, std::shared_ptr<const io::SplatTileSource> source,
                                        std::filesystem::path path) {
        tile_streamers_[node] = SplatTileStreamer::create(std::move(source), makeViewerSplatTensorAllocator());
        tile_stream_paths_[node] = std::move(path);
        auto* const scene_node = scene_.getNodeByUuid(node);
        tile_stream_models_[node] = scene_node ? scene_node->model.get() : nullptr;
        if (scene_node)
            scene_node->model_streamed = true;
    }

    std::optional<std::filesystem::path> SceneManager::tileStreamPath(const core::Uuid& uuid) const {
        const auto it = tile_stream_paths_.find(uuid);
        if (it == tile_stream_paths_.end() || !tile_streamers_.contains(uuid))
            return std::nullopt;
        return it->second;
    }

    std::optional<SplatTileStreamStats> SceneManager::tileStreamStats() const {
        if (tile_streamers_.empty())
            return std::nullopt;
        return tile_streamers_.begin()->second->stats();
    }

    std::optional<std::string> SceneManager::tileMode() const {
        if (!tile_streamers_.empty())
            return "stream";
        for (const auto& uuid : flat_tile_nodes_)
            if (scene_.getNodeByUuid(uuid))
                return "flat";
        return std::nullopt;
    }

    void SceneManager::setupEventHandlers() {

        // Handle PLY commands
        event_handlers_.subscribe<cmd::AddPLY>([this](const auto& cmd) {
            addSplatFile(cmd.path, cmd.name);
        });

        event_handlers_.subscribe<cmd::RemovePLY>([this](const auto& cmd) {
            removePLY(cmd.name, cmd.keep_children);
        });

        event_handlers_.subscribe<cmd::SetPLYVisibility>([this](const auto& cmd) {
            setPLYVisibility(cmd.name, cmd.visible);
        });

        event_handlers_.subscribe<cmd::RemoveNodeById>([this](const auto& cmd) {
            removeNode(static_cast<core::NodeId>(cmd.node_id), cmd.keep_children);
        });

        event_handlers_.subscribe<cmd::RenameNodeById>([this](const auto& cmd) {
            renameNode(static_cast<core::NodeId>(cmd.node_id), cmd.new_name);
        });

        event_handlers_.subscribe<cmd::SetNodeVisibilityById>([this](const auto& cmd) {
            setNodeVisibility(static_cast<core::NodeId>(cmd.node_id), cmd.visible);
        });

        event_handlers_.subscribe<cmd::SetNodeLocked>([this](const auto& cmd) {
            const auto* node = scene_.getNode(cmd.name);
            if (!node || static_cast<bool>(node->locked) == cmd.locked) {
                return;
            }
            const auto history_before = op::SceneGraphMetadataEntry::captureNodes(*this, {cmd.name});
            scene_.setNodeLocked(cmd.name, cmd.locked);
            pushSceneGraphMetadataHistoryEntry(
                *this,
                "Set Lock State",
                history_before,
                op::SceneGraphMetadataEntry::captureNodes(*this, {cmd.name}));
        });

        event_handlers_.subscribe<cmd::ImportColmapCameras>([this](const auto& cmd) {
            loadColmapCamerasOnly(cmd.sparse_path);
        });

        event_handlers_.subscribe<cmd::PrepareTrainingFromScene>([this](const auto&) {
            prepareTrainingFromScene();
        });

        // Handle node cycling with proper event emission for UI updates
        event_handlers_.subscribe<cmd::CyclePLY>([this](const auto&) {
            // Check if rendering manager has split view enabled (in node comparison mode)
            if (services().renderingOrNull()) {
                auto settings = services().renderingOrNull()->getSettings();
                if (lfs::vis::splitViewUsesNodeComparison(settings.split_view_mode)) {
                    // In split mode: advance the offset
                    services().renderingOrNull()->advanceSplitOffset();
                    LOG_DEBUG("Advanced split view offset");
                    return; // Don't cycle visibility when in split view
                }
            }

            if (content_type_ == ContentType::SplatFiles) {
                auto [hidden, shown] = scene_.cycleVisibilityWithNames();

                if (!hidden.empty()) {
                    cmd::SetPLYVisibility{.name = hidden, .visible = false}.emit();
                }
                if (!shown.empty()) {
                    cmd::SetPLYVisibility{.name = shown, .visible = true}.emit();
                    LOG_DEBUG("Cycled to: {}", shown);
                }
            }
        });

        event_handlers_.subscribe<cmd::CropPLY>([this](const auto& cmd) {
            handleCropActivePly(cmd.crop_box, cmd.inverse, cmd.target_node_id);
        });

        event_handlers_.subscribe<cmd::CropPLYEllipsoid>([this](const auto& cmd) {
            handleCropByEllipsoid(cmd.world_transform, cmd.radii, cmd.inverse, cmd.target_node_id);
        });

        event_handlers_.subscribe<cmd::CropPLYPolygon>([this](const auto& cmd) {
            core::CropPolygonData polygon;
            polygon.vertices = cmd.vertices;
            polygon.half_depth = cmd.half_depth;
            polygon.inverse = cmd.inverse;
            handleCropByPolygon(cmd.world_transform, polygon, cmd.target_node_id);
        });

        event_handlers_.subscribe<cmd::FitCropBoxToScene>([this](const auto& cmd) {
            updateCropBoxToFitScene(cmd.use_percentile);
        });

        event_handlers_.subscribe<cmd::FitEllipsoidToScene>([this](const auto& cmd) {
            updateEllipsoidToFitScene(cmd.use_percentile);
        });

        event_handlers_.subscribe<cmd::AddCropBox>([this](const auto& cmd) {
            handleAddCropBox(cmd.node_name);
        });

        event_handlers_.subscribe<cmd::AddCropEllipsoid>([this](const auto& cmd) {
            handleAddCropEllipsoid(cmd.node_name);
        });

        event_handlers_.subscribe<cmd::ResetCropBox>([this](const auto&) {
            handleResetCropBox();
        });

        event_handlers_.subscribe<cmd::ResetEllipsoid>([this](const auto&) {
            handleResetEllipsoid();
        });

        event_handlers_.subscribe<cmd::RenamePLY>([this](const auto& cmd) {
            handleRenamePly(cmd);
        });

        event_handlers_.subscribe<cmd::ReparentNode>([this](const auto& cmd) {
            reparentNode(cmd.node_name, cmd.new_parent_name);
        });

        event_handlers_.subscribe<cmd::ReparentNodeById>([this](const auto& cmd) {
            reparentNode(static_cast<core::NodeId>(cmd.node_id),
                         static_cast<core::NodeId>(cmd.new_parent_id));
        });

        event_handlers_.subscribe<cmd::MoveNodeById>([this](const auto& cmd) {
            moveNode(static_cast<core::NodeId>(cmd.node_id),
                     static_cast<core::NodeId>(cmd.new_parent_id),
                     cmd.index);
        });

        event_handlers_.subscribe<cmd::MoveNodesById>([this](const auto& cmd) {
            std::vector<core::NodeId> ids;
            ids.reserve(cmd.node_ids.size());
            for (const int32_t id : cmd.node_ids)
                ids.push_back(static_cast<core::NodeId>(id));
            moveNodes(ids, static_cast<core::NodeId>(cmd.new_parent_id), cmd.index);
        });

        event_handlers_.subscribe<cmd::GroupNodesById>([this](const auto& cmd) {
            std::vector<core::NodeId> ids;
            ids.reserve(cmd.node_ids.size());
            for (const int32_t id : cmd.node_ids)
                ids.push_back(static_cast<core::NodeId>(id));
            groupNodes(ids);
        });

        event_handlers_.subscribe<cmd::UngroupNodeById>([this](const auto& cmd) {
            ungroupNode(static_cast<core::NodeId>(cmd.node_id));
        });

        event_handlers_.subscribe<cmd::AddGroup>([this](const auto& cmd) {
            addGroupNode(cmd.name, cmd.parent_name);
        });

        event_handlers_.subscribe<cmd::AddGroupByParentId>([this](const auto& cmd) {
            addGroupNode(cmd.name, static_cast<core::NodeId>(cmd.parent_id));
        });

        event_handlers_.subscribe<cmd::DuplicateNode>([this](const auto& cmd) {
            duplicateNodeTree(cmd.name);
        });

        event_handlers_.subscribe<cmd::DuplicateNodeById>([this](const auto& cmd) {
            duplicateNodeTree(static_cast<core::NodeId>(cmd.node_id));
        });

        event_handlers_.subscribe<cmd::MergeGroup>([this](const auto& cmd) {
            mergeGroupNode(cmd.name);
        });

        event_handlers_.subscribe<cmd::MergeGroupById>([this](const auto& cmd) {
            mergeGroupNode(static_cast<core::NodeId>(cmd.node_id));
        });

        // Handle node selection from scene panel (both PLYs and Groups)
        event_handlers_.subscribe<ui::NodeSelected>([this](const auto& event) {
            const bool camera_navigation_selection = event.type == "Camera";
            if (!camera_navigation_selection &&
                services().trainerOrNull() &&
                services().trainerOrNull()->isRunning()) {
                return;
            }

            if (event.type == "PLY" || event.type == "Group" || event.type == "Sequence" ||
                event.type == "Dataset" || event.type == "PointCloud" ||
                event.type == "CameraGroup" || event.type == "Camera") {
                const core::NodeId id = scene_.getNodeIdByName(event.path);
                if (id == core::NULL_NODE)
                    return;
                if (selection_.selectedNodeCount() == 1 && selection_.isNodeSelected(id))
                    return;
                selection_.selectNode(id);
                syncCropBoxToRenderSettings();
            }
        });

        // Handle node deselection (but not during training)
        event_handlers_.subscribe<ui::NodeDeselected>([this](const auto&) {
            if (services().trainerOrNull() && services().trainerOrNull()->isRunning()) {
                return;
            }
            selection_.clearNodeSelection();
        });

        // Gaussian-level selection operations
        event_handlers_.subscribe<cmd::DeleteSelected>([this](const auto&) { deleteSelectedGaussians(); });
        event_handlers_.subscribe<cmd::InvertSelection>([this](const auto&) { invertSelection(); });
        event_handlers_.subscribe<cmd::DeselectAll>([this](const auto&) { deselectAllGaussians(); });
        event_handlers_.subscribe<cmd::SelectAll>([this](const auto&) { selectAllGaussians(); });
        event_handlers_.subscribe<cmd::CopySelection>([this](const auto&) { copySelectionToClipboard(); });
        event_handlers_.subscribe<cmd::CutSelection>([this](const auto&) { cutSelectedGaussians(); });
        event_handlers_.subscribe<cmd::PasteSelection>([this](const auto&) { pasteSelectionFromClipboard(); });
        event_handlers_.subscribe<cmd::SelectBrush>([this](const auto& e) {
            if (const auto result = selectBrush(e.x, e.y, e.radius, e.mode, e.camera_index); !result.success) {
                LOG_WARN("SelectBrush command failed: {}", result.error);
            }
        });
        event_handlers_.subscribe<cmd::SelectRect>([this](const auto& e) {
            if (const auto result = selectRect(e.x0, e.y0, e.x1, e.y1, e.mode, e.camera_index); !result.success) {
                LOG_WARN("SelectRect command failed: {}", result.error);
            }
        });
        event_handlers_.subscribe<cmd::SelectPolygon>([this](const auto& e) {
            if (const auto result = selectPolygon(e.points, e.mode, e.camera_index); !result.success) {
                LOG_WARN("SelectPolygon command failed: {}", result.error);
            }
        });
        event_handlers_.subscribe<cmd::SelectLasso>([this](const auto& e) {
            if (const auto result = selectLasso(e.points, e.mode, e.camera_index); !result.success) {
                LOG_WARN("SelectLasso command failed: {}", result.error);
            }
        });
        event_handlers_.subscribe<cmd::SelectRing>([this](const auto& e) {
            if (const auto result = selectRing(e.x, e.y, e.mode, e.camera_index); !result.success) {
                LOG_WARN("SelectRing command failed: {}", result.error);
            }
        });
        event_handlers_.subscribe<cmd::ApplySelectionMask>([this](const auto& e) { (void)applySelectionMask(e.mask); });

        event_handlers_.subscribe<state::SelectionChanged>([](const auto& event) {
            python::update_selection(event.has_selection, event.count);
        });
    }

    void SceneManager::changeContentType(const ContentType& type) {
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            const char* type_str = (type == ContentType::Empty) ? "Empty" : (type == ContentType::SplatFiles) ? "SplatFiles"
                                                                                                              : "Dataset";
            LOG_DEBUG("Changing content type to: {}", type_str);
            content_type_ = type;
        }
        modifier_manager_->markDirty();
        modifier_manager_->tick();
    }

    std::optional<std::filesystem::path> SceneManager::getPlyPath(const core::Uuid& uuid) const {
        if (uuid.is_nil()) {
            return std::nullopt;
        }
        std::lock_guard<std::mutex> lock(state_mutex_);
        const auto it = splat_paths_.find(uuid);
        if (it == splat_paths_.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    std::optional<std::filesystem::path> SceneManager::getPlyPath(const core::NodeId id) const {
        const auto* node = scene_.getNodeById(id);
        return node ? getPlyPath(node->uuid) : std::nullopt;
    }

    std::optional<std::filesystem::path> SceneManager::getPlyPath(std::string name) const {
        return getPlyPath(scene_.getNodeIdByName(name));
    }

    void SceneManager::setPlyPath(const core::Uuid& uuid, const std::filesystem::path& path) {
        if (uuid.is_nil()) {
            LOG_WARN("Cannot set PLY path for nil node UUID");
            return;
        }
        std::lock_guard<std::mutex> lock(state_mutex_);
        splat_paths_[uuid] = path;
    }

    void SceneManager::setPlyPath(const core::NodeId id, const std::filesystem::path& path) {
        const auto* node = scene_.getNodeById(id);
        if (node) {
            setPlyPath(node->uuid, path);
        }
    }

    void SceneManager::setPlyPath(std::string name, const std::filesystem::path& path) {
        const core::NodeId id = scene_.getNodeIdByName(name);
        if (id == core::NULL_NODE) {
            LOG_WARN("Cannot set PLY path for missing node '{}'", name);
            return;
        }
        setPlyPath(id, path);
    }

    void SceneManager::clearPlyPath(const core::Uuid& uuid) {
        if (uuid.is_nil()) {
            return;
        }
        std::lock_guard<std::mutex> lock(state_mutex_);
        splat_paths_.erase(uuid);
    }

    void SceneManager::clearPlyPath(const core::NodeId id) {
        const auto* node = scene_.getNodeById(id);
        if (node) {
            clearPlyPath(node->uuid);
        }
    }

    static std::optional<SceneManager::ColmapExportSource> colmapExportSource(
        const std::filesystem::path& path, const bool from_scene) {
        if (from_scene && !path.empty())
            return SceneManager::ColmapExportSource{.folder = path, .from_scene = true};
        bool binary = false;
        auto folder = lfs::io::find_colmap_sparse_model_path(path, &binary);
        if (!folder)
            return std::nullopt;
        return SceneManager::ColmapExportSource{.folder = std::move(*folder), .binary = binary};
    }

    void SceneManager::setDatasetPath(const std::filesystem::path& path, const bool colmap_from_scene) {
        auto source = colmapExportSource(path, colmap_from_scene);
        std::lock_guard<std::mutex> lock(state_mutex_);
        dataset_path_ = path;
        colmap_export_source_ = std::move(source);
    }

    void SceneManager::loadSplatFile(const std::filesystem::path& path) {
        LOG_TIMER("SceneManager::loadSplatFile");

        auto load_result = stageSplatFile(path);
        if (!load_result) {
            throw std::runtime_error(load_result.error());
        }
        auto environment = std::move(load_result->environment);
        core::Uuid scan;
        static_cast<void>(attachLoadedSplatFile(path, {}, true, std::move(*load_result), true, false, &scan));
        addEnvironmentNode(scan, std::move(environment));
    }

    bool SceneManager::canClearScene() const {
        const auto* const trainer = services().trainerOrNull();
        return !trainer || getContentType() != ContentType::Dataset ||
               trainer->canPerform(TrainingAction::ClearScene);
    }

    std::expected<lfs::io::LoadResult, std::string> SceneManager::stageSplatFile(
        const std::filesystem::path& path,
        lfs::io::ProgressCallback progress,
        lfs::io::CancelCallback cancel_requested, const bool preserve_raw, std::string* user_error) {
        LOG_TIMER("SceneManager::stageSplatFile");

        try {
            LOG_INFO("Loading splat file: {}", lfs::core::path_to_utf8(path));
            LOG_DEBUG("Creating loader for splat file");
            auto loader = lfs::io::Loader::create();
            // Import gallery coefficients directly into float-capable renderer
            // storage; the loader otherwise encodes pooled SH to q16.
            auto splat_allocator = makeViewerSplatTensorAllocator(preserve_raw);
            lfs::io::LoadOptions options{
                .resize_factor = -1,
                .max_width = 0,
                .images_folder = "images",
                .validate_only = false,
                .progress = std::move(progress),
                .cancel_requested = std::move(cancel_requested),
                .splat_tensor_allocator = splat_allocator,
                .shN_q16 = !preserve_raw && lfs::core::sh_value_quant::enabled()};

            LOG_TRACE("Loading splat file with loader");
            auto load_result = loader->load(path, options);
            if (!load_result) {
                LOG_ERROR("Failed to load splat file: {}", load_result.error().format());
                if (user_error)
                    *user_error = load_result.error().message.empty()
                                      ? std::string(lfs::io::error_code_to_string(load_result.error().code))
                                      : load_result.error().message;
                return std::unexpected(load_result.error().format());
            }
            return std::move(*load_result);
        } catch (const lfs::io::LoadCancelledError& error) {
            return std::unexpected(error.what());
        } catch (const std::exception& error) {
            LOG_ERROR("Failed to stage splat file: {} (path: {})", error.what(),
                      lfs::core::path_to_utf8(path));
            return std::unexpected(error.what());
        }
    }

    std::string SceneManager::attachLoadedSplatFile(const std::filesystem::path& path,
                                                    const std::string& name_hint,
                                                    const bool is_visible,
                                                    lfs::io::LoadResult load_result,
                                                    const bool replace_scene,
                                                    const bool defer_import_license, core::Uuid* imported_uuid, uint32_t* import_selection_generation, const bool internal_import, const bool defer_mip_sync) {
        LOG_TIMER("SceneManager::attachLoadedSplatFile");

        try {
            core::Scene::Transaction txn(scene_);
            auto splat_allocator = makeViewerSplatTensorAllocator();
            if (auto* splat_data = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result.data);
                splat_data && *splat_data && splat_allocator &&
                !lfs::io::splatTensorsRendererReady(**splat_data)) {
                if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(**splat_data, splat_allocator);
                    !migrated) {
                    throw std::runtime_error(migrated.error().format());
                }
            }
            quantizeViewerLoadedPlyShN(path, load_result);
            if (replace_scene && !clear(internal_import)) {
                throw std::runtime_error(LOC("file_drop.blocked_during_training"));
            }
            scene_.setCombinedModelAllocator(splat_allocator);

            std::string attached_name;

            const std::string base_name = name_hint.empty() ? lfs::io::splat_import_name(path) : name_hint;
            std::string name = base_name;
            if (!replace_scene) {
                int counter = 1;
                while (scene_.getNode(name) != nullptr) {
                    name = std::format("{}_{}", base_name, counter++);
                }
            }

            auto ext = lfs::core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
            state::SceneLoaded::Type file_type = state::SceneLoaded::Type::PLY;
            if (ext == ".sog" || lfs::io::is_ssog_path(path)) {
                file_type = state::SceneLoaded::Type::SOG;
            } else if (ext == ".spz") {
                file_type = state::SceneLoaded::Type::SPZ;
            } else if (ext == ".rad") {
                file_type = state::SceneLoaded::Type::RAD;
            }

            core::NodeId attached_node_id = core::NULL_NODE;
            size_t attached_point_count = 0;

            auto* mesh_data = std::get_if<std::shared_ptr<lfs::core::MeshData>>(&load_result.data);
            if (mesh_data && *mesh_data) {
                LOG_INFO("Adding mesh '{}' ({} vertices, {} faces)", name,
                         (*mesh_data)->vertex_count(), (*mesh_data)->face_count());
                const core::NodeId node_id = scene_.addMesh(name, *mesh_data, core::NULL_NODE, imported_uuid);
                if (node_id == core::NULL_NODE) {
                    throw std::runtime_error("Failed to add mesh node '" + name + "'");
                }
                scene_.setNodeVisibility(node_id, is_visible);
                const auto* const added = scene_.getNodeById(node_id);
                assert(added);
                const std::string added_name = added ? added->name : name;

                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    content_type_ = ContentType::SplatFiles;
                    splat_paths_.clear();
                    splat_paths_[added->uuid] = path;
                }

                state::SceneLoaded{
                    .scene = nullptr,
                    .path = path,
                    .type = file_type,
                    .num_gaussians = 0}
                    .emit();

                python::set_application_scene(&scene_);

                state::PLYAdded{
                    .name = added_name,
                    .uuid = added->uuid,
                    .node_gaussians = 0,
                    .total_gaussians = scene_.getTotalGaussianCount(),
                    .is_visible = is_visible,
                    .parent_name = "",
                    .is_group = false,
                    .node_type = static_cast<int>(core::NodeType::MESH)}
                    .emit();

                if (is_visible)
                    selectNode(node_id, import_selection_generation);

                attached_name = added_name;
            } else {
                auto* splat_data = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result.data);
                if (!splat_data || !*splat_data) {
                    LOG_ERROR("Expected splat/mesh file but got different data type from: {}", lfs::core::path_to_utf8(path));
                    throw std::runtime_error("Expected splat/mesh file but got different data type");
                }

                const size_t gaussian_count = (*splat_data)->size();
                LOG_DEBUG("Adding '{}' to scene with {} gaussians", name, gaussian_count);

                const core::NodeId node_id = scene_.addSplat(
                    name,
                    std::make_unique<lfs::core::SplatData>(std::move(**splat_data)), core::NULL_NODE, imported_uuid);
                if (node_id == core::NULL_NODE) {
                    throw std::runtime_error("Failed to add splat node '" + name + "'");
                }
                scene_.setNodeVisibility(node_id, is_visible);
                scene_.getNodeById(node_id)->point_cloud_source = load_result.point_cloud_source;
                const auto* const added = scene_.getNodeById(node_id);
                assert(added);
                const std::string added_name = added ? added->name : name;
                if (added && load_result.tile_source)
                    attachTileStream(added->uuid, std::move(load_result.tile_source), path);
                else if (added && load_result.is_tileset)
                    recordFlatTileNode(added->uuid);

                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    content_type_ = ContentType::SplatFiles;
                    splat_paths_.clear();
                    splat_paths_[added->uuid] = path;
                }

                state::SceneLoaded{
                    .scene = nullptr,
                    .path = path,
                    .type = file_type,
                    .num_gaussians = scene_.getTotalGaussianCount()}
                    .emit();

                python::set_application_scene(&scene_);

                state::PLYAdded{
                    .name = added_name,
                    .uuid = added->uuid,
                    .node_gaussians = gaussian_count,
                    .total_gaussians = scene_.getTotalGaussianCount(),
                    .is_visible = is_visible,
                    .parent_name = "",
                    .is_group = false,
                    .node_type = static_cast<int>(core::NodeType::SPLAT)}
                    .emit();

                const auto* splat_for_cropbox = scene_.getNodeById(node_id);
                if (splat_for_cropbox) {
                    // RAD assets always enter LOD mode; availability still reflects tree presence.
                    const bool is_rad = ext == ".rad";
                    const bool has_lod_tree =
                        (is_rad && splat_for_cropbox->model &&
                         splat_for_cropbox->model->lod_tree &&
                         splat_for_cropbox->model->lod_tree->has_tree());
                    if (auto* rm = services().renderingOrNull()) {
                        rm->setLodAvailable(has_lod_tree);
                        rm->setLodEnabled(is_rad);
                        if (!defer_mip_sync && scene_.isNodeEffectivelyVisible(node_id) &&
                            splat_for_cropbox->model) {
                            const bool loaded_antialiased = splat_for_cropbox->model->is_antialiased();
                            auto settings = rm->getSettings();
                            if ((replace_scene && settings.mip_filter != loaded_antialiased) ||
                                (!replace_scene && loaded_antialiased && !settings.mip_filter)) {
                                settings.mip_filter = loaded_antialiased;
                                rm->updateSettings(settings);
                                LOG_INFO("Synced viewer mip filter with loaded splat: {}",
                                         loaded_antialiased ? "enabled" : "disabled");
                            }
                        }
                    }
                    if (is_rad) {
                        LOG_INFO("RAD file loaded; LOD viewer mode auto-enabled (tree: {})",
                                 has_lod_tree ? "available" : "missing");
                    }

                    const core::NodeId cropbox_id = scene_.getCropBoxForSplat(splat_for_cropbox->id);
                    if (cropbox_id != core::NULL_NODE) {
                        const auto* cropbox_node = scene_.getNodeById(cropbox_id);
                        if (cropbox_node) {
                            LOG_DEBUG("Emitting PLYAdded for cropbox '{}'", cropbox_node->name);
                            state::PLYAdded{
                                .name = cropbox_node->name,
                                .uuid = cropbox_node->uuid,
                                .node_gaussians = 0,
                                .total_gaussians = scene_.getTotalGaussianCount(),
                                .is_visible = true,
                                .parent_name = added_name,
                                .is_group = false,
                                .node_type = static_cast<int>(core::NodeType::CROPBOX)}
                                .emit();
                        }
                    }
                }

                if (splat_for_cropbox &&
                    scene_.getCropBoxForSplat(splat_for_cropbox->id) != core::NULL_NODE) {
                    updateCropBoxToFitScene(true);
                }

                if (is_visible)
                    selectNode(node_id, import_selection_generation);

                // Check for companion PPISP file
                auto ppisp_path = lfs::training::find_ppisp_companion(path);
                if (!ppisp_path.empty()) {
                    LOG_INFO("Found PPISP companion file: {}", lfs::core::path_to_utf8(ppisp_path));
                    loadPPISPCompanion(ppisp_path);
                }

                attached_name = added_name;
                attached_node_id = node_id;
                attached_point_count = gaussian_count;
            }

            // Standalone point-cloud PLYs (non-Gaussian PLY files) have no trained scales or
            // opacities and should render crisp points with a scale-appropriate point size.
            // Standalone Gaussian splats and meshes reset to standard splat rendering.
            if (load_result.point_cloud_source && attached_node_id != core::NULL_NODE) {
                ui::PointCloudModeChanged{
                    .enabled = true,
                    .voxel_size = computePointCloudVoxelSizeForNode(scene_, attached_node_id, attached_point_count)}
                    .emit();
            } else {
                ui::PointCloudModeChanged{
                    .enabled = false,
                    .voxel_size = DEFAULT_VOXEL_SIZE}
                    .emit();
            }

            if (!defer_import_license && load_result.license_bytes && import_license_callback_)
                import_license_callback_(load_result.license_bytes);
            return attached_name;

        } catch (const std::exception& e) {
            LOG_ERROR("Failed to load splat file: {} (path: {})", e.what(), lfs::core::path_to_utf8(path));
            throw;
        }
    }

    void SceneManager::loadPPISPCompanion(const std::filesystem::path& ppisp_path) {
        try {
            auto loaded = AppearanceTensorModel::load(ppisp_path, lfs::core::default_gpu_backend());
            if (!loaded) {
                LOG_ERROR("Failed to load PPISP file: {}", lfs::format_for_developer(loaded.error()));
                return;
            }
            setAppearanceModel(std::move(*loaded));
            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                ppisp_path_ = ppisp_path;
            }
            ui::AppearanceModelLoaded{.has_controller = appearance_tensor_model_->hasController()}.emit();

        } catch (const std::exception& e) {
            LOG_ERROR("Failed to load PPISP companion: {}", e.what());
        }
    }

    std::string SceneManager::attachLoadedSplatNode(const std::filesystem::path& path,
                                                    const std::string& name_hint,
                                                    const bool is_visible,
                                                    lfs::io::LoadResult load_result,
                                                    const bool preserve_raw, const core::NodeId parent,
                                                    const bool defer_import_license, core::Uuid* imported_uuid, uint32_t* import_selection_generation, const bool defer_mip_sync) {
        LOG_TIMER_TRACE("SceneManager::attachLoadedSplatNode");

        try {
            auto splat_allocator = makeViewerSplatTensorAllocator();
            scene_.setCombinedModelAllocator(splat_allocator);
            if (auto* splat_data = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result.data);
                splat_data && *splat_data && splat_allocator &&
                !lfs::io::splatTensorsRendererReady(**splat_data)) {
                if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(**splat_data, splat_allocator);
                    !migrated) {
                    throw std::runtime_error(migrated.error().format());
                }
            }
            if (!preserve_raw)
                quantizeViewerLoadedPlyShN(path, load_result);

            const std::string base_name = name_hint.empty() ? lfs::io::splat_import_name(path) : name_hint;
            std::string name = base_name;
            int counter = 1;
            while (scene_.getNode(name) != nullptr) {
                name = std::format("{}_{}", base_name, counter++);
            }

            auto* mesh_data = std::get_if<std::shared_ptr<lfs::core::MeshData>>(&load_result.data);
            if (mesh_data && *mesh_data) {
                const core::NodeId node_id = scene_.addMesh(name, *mesh_data, core::NULL_NODE, imported_uuid);
                if (node_id == core::NULL_NODE) {
                    throw std::runtime_error("Failed to add mesh node '" + name + "'");
                }
                scene_.setNodeVisibility(node_id, is_visible);
                const auto* const added = scene_.getNodeById(node_id);
                assert(added);
                const std::string added_name = added ? added->name : name;
                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    splat_paths_[added->uuid] = path;
                }

                state::PLYAdded{
                    .name = added_name,
                    .uuid = added->uuid,
                    .node_gaussians = 0,
                    .total_gaussians = scene_.getTotalGaussianCount(),
                    .is_visible = is_visible,
                    .parent_name = "",
                    .is_group = false,
                    .node_type = static_cast<int>(core::NodeType::MESH)}
                    .emit();

                if (is_visible)
                    selectNode(node_id, import_selection_generation);

                LOG_DEBUG("Added mesh '{}' ({} vertices, {} faces)", added_name,
                          (*mesh_data)->vertex_count(), (*mesh_data)->face_count());
                return added_name;
            }

            auto* splat_data = std::get_if<std::shared_ptr<lfs::core::SplatData>>(&load_result.data);
            if (!splat_data || !*splat_data) {
                throw std::runtime_error("Expected splat or mesh file");
            }

            const size_t gaussian_count = (*splat_data)->size();
            const core::NodeId node_id = scene_.addSplat(
                name,
                std::make_unique<lfs::core::SplatData>(std::move(**splat_data)), parent, imported_uuid);
            if (node_id == core::NULL_NODE) {
                throw std::runtime_error("Failed to add splat node '" + name + "'");
            }
            scene_.setNodeVisibility(node_id, is_visible);
            scene_.getNodeById(node_id)->point_cloud_source = load_result.point_cloud_source;
            const auto* const added = scene_.getNodeById(node_id);
            assert(added);
            const std::string added_name = added ? added->name : name;
            if (added && load_result.tile_source)
                attachTileStream(added->uuid, std::move(load_result.tile_source), path);
            else if (added && load_result.is_tileset)
                recordFlatTileNode(added->uuid);

            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                splat_paths_[added->uuid] = path;
            }

            // RAD assets always enter LOD mode; availability still reflects tree presence.
            auto add_ext = lfs::core::path_to_utf8(path.extension());
            std::transform(add_ext.begin(), add_ext.end(), add_ext.begin(), ::tolower);
            const auto* splat_for_cropbox = scene_.getNodeById(node_id);
            if (splat_for_cropbox) {
                const bool is_rad = add_ext == ".rad";
                const bool has_lod_tree =
                    (is_rad && splat_for_cropbox->model &&
                     splat_for_cropbox->model->lod_tree &&
                     splat_for_cropbox->model->lod_tree->has_tree());
                if (auto* rm = services().renderingOrNull()) {
                    rm->setLodAvailable(has_lod_tree);
                    rm->setLodEnabled(is_rad);
                    if (!defer_mip_sync && scene_.isNodeEffectivelyVisible(node_id) &&
                        splat_for_cropbox->model && splat_for_cropbox->model->is_antialiased()) {
                        auto settings = rm->getSettings();
                        if (!settings.mip_filter) {
                            settings.mip_filter = true;
                            rm->updateSettings(settings);
                            LOG_INFO("Synced viewer mip filter with added splat: enabled");
                        }
                    }
                }
                if (is_rad) {
                    LOG_INFO("RAD file added; LOD viewer mode auto-enabled (tree: {})",
                             has_lod_tree ? "available" : "missing");
                }
            }

            state::PLYAdded{
                .name = added_name,
                .uuid = added->uuid,
                .node_gaussians = gaussian_count,
                .total_gaussians = scene_.getTotalGaussianCount(),
                .is_visible = is_visible,
                .parent_name = "",
                .is_group = false,
                .node_type = static_cast<int>(core::NodeType::SPLAT)}
                .emit();

            if (is_visible)
                selectNode(node_id, import_selection_generation);

            if (load_result.point_cloud_source && is_visible) {
                bool has_gaussian_splat = false;
                for (const auto* n : scene_.getNodes()) {
                    if (n && n->visible && n->type == core::NodeType::SPLAT && !n->point_cloud_source && n->model && n->model->size() > 0) {
                        has_gaussian_splat = true;
                        break;
                    }
                }
                if (!has_gaussian_splat) {
                    ui::PointCloudModeChanged{
                        .enabled = true,
                        .voxel_size = computePointCloudVoxelSizeForNode(scene_, node_id, gaussian_count)}
                        .emit();
                }
            }

            auto ppisp_path = preserve_raw ? std::filesystem::path{} : lfs::training::find_ppisp_companion(path);
            if (!ppisp_path.empty()) {
                LOG_INFO("Found PPISP companion file: {}", lfs::core::path_to_utf8(ppisp_path));
                loadPPISPCompanion(ppisp_path);
            }

            LOG_DEBUG("Added '{}' ({} gaussians)", added_name, gaussian_count);
            if (!defer_import_license && load_result.license_bytes && import_license_callback_)
                import_license_callback_(load_result.license_bytes);
            return added_name;

        } catch (const std::exception& e) {
            LOG_ERROR("Failed to add splat file: {} (path: {})", e.what(), lfs::core::path_to_utf8(path));
            throw;
        }
    }

    std::string SceneManager::addSplatFile(const std::filesystem::path& path,
                                           const std::string& name_hint,
                                           const bool is_visible) {
        if (content_type_ != ContentType::SplatFiles) {
            loadSplatFile(path);
            return lfs::io::splat_import_name(path);
        }

        auto load_result = stageSplatFile(path);
        if (!load_result) {
            throw std::runtime_error(load_result.error());
        }
        auto environment = std::move(load_result->environment);
        core::Uuid scan;
        auto name = attachLoadedSplatNode(path, name_hint, is_visible, std::move(*load_result),
                                          false, core::NULL_NODE, false, &scan);
        addEnvironmentNode(scan, std::move(environment));
        return name;
    }

    void SceneManager::addEnvironmentNode(const core::Uuid& scan, std::shared_ptr<core::SplatData> environment) {
        const auto* const scan_node = scene_.getNodeByUuid(scan);
        if (!environment || environment->size() == 0 || !scan_node)
            return;
        try {
            if (auto allocator = makeViewerSplatTensorAllocator();
                allocator && !lfs::io::splatTensorsRendererReady(*environment)) {
                if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*environment, allocator); !migrated)
                    throw std::runtime_error(migrated.error().format());
            }
            const std::string name = makeUniqueNodeName(scene_, scan_node->name + "_env");
            const size_t gaussian_count = environment->size();
            core::Uuid uuid;
            {
                core::Scene::Transaction txn(scene_);
                const core::NodeId id = scene_.addSplat(
                    name, std::make_unique<core::SplatData>(std::move(*environment)), scan_node->parent_id, &uuid);
                if (id == core::NULL_NODE)
                    throw std::runtime_error("Failed to add splat node '" + name + "'");
                scene_.setNodeVisibility(id, false);
            }
            state::PLYAdded{
                .name = name,
                .uuid = uuid,
                .node_gaussians = gaussian_count,
                .total_gaussians = scene_.getTotalGaussianCount(),
                .is_visible = false,
                .parent_name = "",
                .is_group = false,
                .node_type = static_cast<int>(core::NodeType::SPLAT)}
                .emit();
            LOG_INFO("Added environment '{}' ({} gaussians), hidden", name, gaussian_count);
        } catch (const std::exception& e) {
            LOG_WARN("Environment not added: {}", e.what());
        }
    }

    size_t SceneManager::consolidateNodeModels() {
        return scene_.consolidateNodeModels();
    }

    void SceneManager::scheduleConsolidatedCompaction() {
        auto snapshot = scene_.captureConsolidatedCompaction();
        if (!snapshot) {
            return;
        }

        {
            std::lock_guard lock(consolidated_compaction_mutex_);
            if (consolidated_compaction_running_) {
                consolidated_compaction_pending_ = true;
                return;
            }
            consolidated_compaction_running_ = true;
            consolidated_compaction_pending_ = false;
        }

        auto* viewer = services().guiOrNull() ? services().guiOrNull()->getViewer() : nullptr;
        consolidated_compaction_thread_ = std::jthread(
            [this, viewer, snapshot = std::move(*snapshot)](std::stop_token stop_token) mutable {
                std::vector<core::Scene::ConsolidatedNodeSlot> compacted_slots;
                std::shared_ptr<core::SplatData> compacted_model;
                try {
                    compacted_model = core::Scene::compactConsolidatedSnapshot(snapshot, compacted_slots);
                } catch (const std::exception& e) {
                    LOG_ERROR("Consolidated model compaction failed: {}", e.what());
                    std::lock_guard lock(consolidated_compaction_mutex_);
                    consolidated_compaction_running_ = false;
                    consolidated_compaction_pending_ = true;
                    return;
                } catch (...) {
                    LOG_ERROR("Consolidated model compaction failed with an unknown exception");
                    std::lock_guard lock(consolidated_compaction_mutex_);
                    consolidated_compaction_running_ = false;
                    consolidated_compaction_pending_ = true;
                    return;
                }
                if (stop_token.stop_requested()) {
                    std::lock_guard lock(consolidated_compaction_mutex_);
                    consolidated_compaction_running_ = false;
                    consolidated_compaction_pending_ = false;
                    return;
                }

                struct PendingPublish {
                    uint64_t generation = 0;
                    uint64_t deleted_mask_version = 0;
                    std::shared_ptr<const core::SplatData> old_model;
                    std::shared_ptr<core::SplatData> compacted_model;
                    std::vector<core::Scene::ConsolidatedNodeSlot> compacted_slots;
                };
                auto state = std::make_shared<PendingPublish>(PendingPublish{
                    .generation = snapshot.generation,
                    .deleted_mask_version = snapshot.deleted_mask_version,
                    .old_model = std::move(snapshot.model),
                    .compacted_model = std::move(compacted_model),
                    .compacted_slots = std::move(compacted_slots),
                });

                auto publish = [this, state]() mutable {
                    bool installed = false;
                    try {
                        if (auto* rendering = services().renderingOrNull()) {
                            rendering->releaseSceneModelResources();
                        }

                        installed = scene_.installConsolidatedCompaction(
                            state->compacted_model,
                            std::move(state->compacted_slots),
                            state->generation,
                            state->deleted_mask_version);
                        if (installed) {
                            scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
                            if (auto* rendering = services().renderingOrNull()) {
                                rendering->markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
                            }
                        }
                    } catch (const std::exception& e) {
                        LOG_ERROR("Failed to publish consolidated model compaction: {}", e.what());
                    } catch (...) {
                        LOG_ERROR("Failed to publish consolidated model compaction: unknown exception");
                    }

                    bool rerun = !installed;
                    {
                        std::lock_guard lock(consolidated_compaction_mutex_);
                        consolidated_compaction_running_ = false;
                        rerun = rerun || consolidated_compaction_pending_;
                        consolidated_compaction_pending_ = false;
                    }
                    if (rerun) {
                        if (!installed && state->compacted_model) {
                            retireSplatModelAsync(std::move(state->compacted_model));
                        }
                        retireSplatModelAsync(std::move(state->old_model));
                        try {
                            scheduleConsolidatedCompaction();
                        } catch (const std::exception& e) {
                            LOG_ERROR("Failed to reschedule consolidated model compaction: {}", e.what());
                        } catch (...) {
                            LOG_ERROR("Failed to reschedule consolidated model compaction: unknown exception");
                        }
                    } else {
                        retireSplatModelAsync(std::move(state->old_model));
                    }
                };

                auto cancel = [this, state]() mutable {
                    std::lock_guard lock(consolidated_compaction_mutex_);
                    consolidated_compaction_running_ = false;
                    consolidated_compaction_pending_ = false;
                    state.reset();
                };

                if (viewer && viewer->postWork(Visualizer::WorkItem{
                                  .run = std::move(publish),
                                  .cancel = std::move(cancel),
                              })) {
                    return;
                }

                std::lock_guard lock(consolidated_compaction_mutex_);
                consolidated_compaction_running_ = false;
                consolidated_compaction_pending_ = true;
            });
    }

    void SceneManager::drainGpuForTensorRelease() {
        if (auto* const rendering = services().renderingOrNull()) {
            rendering->clearViewportSceneImage();
            // Stop asynchronous page decoding and uploads before device idle
            // and before the scene releases the model and its mapped metadata.
            rendering->releaseSceneModelResources();
        }
        if (auto* const window_mgr = services().windowOrNull()) {
            if (auto* const graphics = window_mgr->getGraphicsContext()) {
                (void)graphics->waitIdle();
            }
        }
    }

    void SceneManager::forgetTileStreams() {
        tile_streamers_.clear();
        tile_stream_models_.clear();
        tile_stream_paths_.clear();
        flat_tile_nodes_.clear();
    }

    // Members destruct in reverse order. A refused trainer still points at its private scene.
    struct SceneManager::PreparedDataset {
        std::unique_ptr<core::Scene> scene;
        std::optional<TrainerManager::PreparedTrainer> trainer;
        core::param::TrainingParameters params;
        std::filesystem::path root;
        std::optional<ColmapExportSource> source;
        std::optional<InMemoryDatasetBackup> backup;
    };

    bool SceneManager::replaceScene(const bool trainer_already_cleared, const bool internal_import, PreparedDataset* replacement) {
        if (auto* gui = services().guiOrNull();
            gui && services().sceneOrNull() == this && gui->asyncTasks().collisionWorkerActive()) {
            gui->asyncTasks().cancelCollision();
            LOG_WARN("Scene reset deferred while the collision worker is stopping");
            return false;
        }
        auto* const trainer = services().trainerOrNull();
        if (replacement && ((replacement->trainer && !trainer) || !canClearScene()))
            return false;
        // Drain before any outgoing tensor can be freed by a synchronous GUI callback.
        drainGpuForTensorRelease();
        if (!trainer_already_cleared && trainer) {
            auto* next = replacement && replacement->trainer ? &*replacement->trainer : nullptr;
            if (!trainer->retireTrainer(next))
                return false;
        }
        modifier_manager_->clear();

        const auto invalidate = [&] {
            if (services().sceneOrNull() == this &&
                op::operators().activeModalId() == op::to_string(op::BuiltinOp::AlignPickPoint))
                op::operators().cancelModalOperator();
            if (!internal_import)
                state::SceneReplacing{.scene = &scene_}.emit();
            selection_.clearNodeSelection();
            selection_.invalidateNodeMask();
            clearAppearanceModel();
            clearMeshCpuCache();
            mask_discovery_cache_.clear();
        };
        // The old dataset graph stays alive through observer dispatch.
        if (replacement) {
            replacement->scene = scene_.commitRestoreStage(std::move(replacement->scene));
#if LFS_BUILD_TRAINER
            if (replacement->trainer)
                replacement->trainer->trainer->adoptRestoredScene(scene_);
#endif
        } else {
            invalidate();
            scene_.clear(true);
        }
        {
            std::lock_guard lock(state_mutex_);
            content_type_ = replacement ? ContentType::Dataset : ContentType::Empty;
            cached_render_state_.reset();
            splat_paths_.clear();
            colmap_sparse_path_.clear();
            ppisp_path_.clear();
            merged_point_cloud_cache_.reset();
            cached_camera_groups_ = {};
            if (replacement) {
                dataset_path_ = std::move(replacement->root);
                colmap_export_source_ = std::move(replacement->source);
                in_memory_dataset_backup_ = std::move(replacement->backup);
                cached_params_ = std::move(replacement->params);
            } else {
                dataset_path_.clear();
                colmap_export_source_.reset();
                in_memory_dataset_backup_.reset();
                cached_params_.reset();
            }
        }

        if (replacement && trainer) {
            trainer->setScene(&scene_);
            if (replacement->trainer)
                trainer->installTrainer(std::move(*replacement->trainer));
        }
        try {
            if (replacement) {
                op::undoHistory().clear();
                forgetTileStreams();
                invalidate();
            }
            lfs::core::Tensor::trim_memory_pool();
            python::set_application_scene(&scene_);
            if (lfs::io::CacheLoader::hasInstance())
                lfs::io::CacheLoader::getInstance().reset_cache();
            state::SceneCleared{}.emit();
        } catch (const std::exception& error) {
            LOG_ERROR("Scene committed but cleanup failed: {}", error.what());
        }
        return true;
    }

    SceneManager::TrainingRemovalImpact SceneManager::classifyTrainingRemovalImpact(const core::NodeId id) const {
        const auto* root = scene_.getNodeById(id);
        if (!root) {
            return TrainingRemovalImpact::None;
        }

        // A transient training model is a preview the trainer never trained
        // (e.g. a model trained elsewhere); removing it, or a node above it,
        // leaves the trainer alone, and the scene clears the binding.
        const auto* const bound = scene_.getNodeByUuid(scene_.getTrainingModelNodeUuid());
        for (const auto* training_node = bound && !bound->transient ? bound : nullptr; training_node;) {
            if (training_node->id == root->id) {
                return TrainingRemovalImpact::TrainingModel;
            }
            training_node = training_node->parent_id == core::NULL_NODE
                                ? nullptr
                                : scene_.getNodeById(training_node->parent_id);
        }

        std::vector<core::NodeId> pending{root->id};
        while (!pending.empty()) {
            const core::NodeId pending_id = pending.back();
            pending.pop_back();

            const auto* node = scene_.getNodeById(pending_id);
            if (!node) {
                continue;
            }

            if (node->type == core::NodeType::CAMERA &&
                node->camera &&
                node->training_enabled) {
                return TrainingRemovalImpact::ActiveTrainingCamera;
            }

            pending.insert(pending.end(), node->children.begin(), node->children.end());
        }
        return TrainingRemovalImpact::None;
    }

    std::expected<void, std::string> SceneManager::validateNodeRemoval(const core::NodeId id,
                                                                       const TrainingRemovalImpact impact) const {
        const auto* node = scene_.getNodeById(id);
        if (!node) {
            return {};
        }

        if (scene_.cameraRemovalError(id))
            return std::unexpected(std::string(LOC("scene.remove_temporal_camera_group")));

        if (lfs::core::is_skybox_handle(*node)) {
            if (const auto* trainer = services().trainerOrNull(); trainer && trainer->hasTrainer()) {
                return std::unexpected("Cannot delete the learned skysphere while training is attached");
            }
        }

        if (const auto* locked = firstLockedNode(scene_, id)) {
            return std::unexpected(
                std::format("Cannot delete '{}': node is locked", locked->name));
        }

        auto* trainer = services().trainerOrNull();
        if (!trainer || impact == TrainingRemovalImpact::None) {
            return {};
        }

        if (trainer->canPerform(TrainingAction::DeleteTrainingNode)) {
            return {};
        }

        return std::unexpected(
            std::format("Cannot delete '{}': {}", node->name, trainer->getActionBlockedReason(TrainingAction::DeleteTrainingNode)));
    }

    std::expected<void, std::string> SceneManager::canRemoveNode(const core::NodeId id) const {
        const auto* node = scene_.getNodeById(id);
        if (!node) {
            return {};
        }
        return validateNodeRemoval(id, classifyTrainingRemovalImpact(id));
    }

    std::expected<void, std::string> SceneManager::removeNodeImpl(const core::NodeId id,
                                                                  const bool keep_children,
                                                                  const HistoryMode history_mode) {
        assert(id != core::NULL_NODE);
        return removeNodeImpl(id, keep_children, history_mode, classifyTrainingRemovalImpact(id));
    }

    std::expected<void, std::string> SceneManager::removeNodeImpl(const core::NodeId id,
                                                                  const bool keep_children,
                                                                  const HistoryMode history_mode,
                                                                  const TrainingRemovalImpact training_removal_impact, const bool internal_import) {
        assert(id != core::NULL_NODE);

        const auto* node_to_remove = scene_.getNodeById(id);
        if (!node_to_remove) {
            return {};
        }
        std::string node_name = node_to_remove->name;
        assert(!node_name.empty());

        if (const auto result = validateNodeRemoval(id, training_removal_impact); !result) {
            return result;
        }
        const bool removes_training_model = training_removal_impact == TrainingRemovalImpact::TrainingModel;

        bool trainer_cleared = false;
        const bool removing_only_transient =
            keep_children ? node_to_remove->transient : isTransientSubtree(scene_, id);
        const bool record_history = history_mode != HistoryMode::Skip && !removing_only_transient;
        const bool removes_sequence_crop = node_to_remove->cropRole() &&
                                           isSequenceFrame(scene_, node_to_remove->parent_id);
        const bool capture_full_scene = history_mode != HistoryMode::Record && !removes_sequence_crop;
        const bool preserve_node_ids = history_mode == HistoryMode::RecordPreserveIds;
        auto history_options = sceneGraphCaptureOptions(true, true);
        history_options.preserve_node_ids = preserve_node_ids;
        if (removes_sequence_crop) {
            history_options.scoped_topology = true;
        }
        std::optional<op::SceneGraphStateSnapshot> history_before;
        if (record_history) {
            std::vector<core::Uuid> payload_uuids;
            if (keep_children) {
                payload_uuids.push_back(node_to_remove->uuid);
            } else {
                collectSubtreeUuids(scene_, id, payload_uuids);
            }
            history_options.payload_uuids = std::move(payload_uuids);
            history_before = op::SceneGraphPatchEntry::captureStateByIds(
                *this,
                capture_full_scene ? scene_.getRootNodes() : std::vector<core::NodeId>{id},
                history_options);
        }

        if (removes_training_model) {
            if (auto* trainer = services().trainerOrNull()) {
                LOG_INFO("Stopping training due to node deletion: {}", node_name);
                trainer->stopTraining();
                if (!trainer->waitForCompletion() || !trainer->clearTrainer()) {
                    return std::unexpected("Cannot remove the training model while its worker is still stopping");
                }
                scene_.setTrainingModelNode("");
                trainer_cleared = true;
            }
        }

        node_to_remove = scene_.getNodeById(id);
        if (!node_to_remove) {
            return {};
        }
        node_name = node_to_remove->name;
        assert(!node_name.empty());

        std::vector<core::NodeId> promoted_children;
        if (record_history && keep_children) {
            promoted_children.reserve(node_to_remove->children.size());
            for (const auto child_id : node_to_remove->children) {
                if (scene_.getNodeById(child_id)) {
                    promoted_children.push_back(child_id);
                }
            }
        }

        std::string parent_name;
        if (node_to_remove->parent_id != core::NULL_NODE) {
            if (const auto* parent = scene_.getNodeById(node_to_remove->parent_id)) {
                parent_name = parent->name;
            }
        }

        const core::NodeId removed_parent_id = node_to_remove->parent_id;
        const core::NodeType removed_type = node_to_remove->type;
        const bool removed_selected_crop_volume =
            (removed_type == core::NodeType::CROPBOX || removed_type == core::NodeType::ELLIPSOID ||
             removed_type == core::NodeType::CROP_POLYGON) &&
            selection_.isNodeSelected(id);
        bool removes_camera_nodes = false;
        bool removes_scene_model_resources =
            node_to_remove->type == core::NodeType::SPLAT ||
            node_to_remove->type == core::NodeType::POINTCLOUD;
        bool removes_mesh_nodes = node_to_remove->type == core::NodeType::MESH;
        std::vector<core::NodeId> ids_to_deselect;
        std::vector<core::Uuid> uuids_to_remove;
        const core::Uuid removed_uuid = node_to_remove->uuid;
        if (!keep_children) {
            std::function<void(core::NodeId)> collect = [&](core::NodeId id) {
                ids_to_deselect.push_back(id);
                if (const auto* node = scene_.getNodeById(id)) {
                    uuids_to_remove.push_back(node->uuid);
                    removes_camera_nodes = removes_camera_nodes || node->type == core::NodeType::CAMERA;
                    removes_scene_model_resources = removes_scene_model_resources ||
                                                    node->type == core::NodeType::SPLAT ||
                                                    node->type == core::NodeType::POINTCLOUD;
                    removes_mesh_nodes = removes_mesh_nodes || node->type == core::NodeType::MESH;
                    for (const core::NodeId child_id : node->children) {
                        collect(child_id);
                    }
                }
            };
            collect(id);
        } else {
            ids_to_deselect.push_back(id);
            uuids_to_remove.push_back(removed_uuid);
            removes_camera_nodes = node_to_remove->type == core::NodeType::CAMERA;
        }
        if (auto* gui = services().guiOrNull();
            ids_to_deselect.size() == scene_.getNodeCount() && gui &&
            gui->asyncTasks().deferSceneReplacement([this, removed_uuid, keep_children, history_mode, internal_import] {
                if (const auto* node = scene_.getNodeByUuid(removed_uuid))
                    if (auto result = removeNodeImpl(node->id, keep_children, history_mode,
                                                     classifyTrainingRemovalImpact(node->id), internal_import);
                        !result)
                        LOG_ERROR("Deferred node removal failed: {}", result.error());
            }))
            return {};

        if (removes_scene_model_resources) {
            drainGpuForTensorRelease();
            if (auto* rendering = services().renderingOrNull())
                rendering->releaseSceneModelResources();
        } else if (removes_mesh_nodes) {
            if (auto* rendering = services().renderingOrNull())
                rendering->clearVulkanMeshFrames();
        }

        auto detached_models = scene_.detachSplatModelsForRemoval(id, keep_children);
        if (history_before) {
            attachDetachedSplatModels(*history_before, detached_models);
        }
        {
            std::optional<core::Scene::Transaction> transient_tx;
            if (removing_only_transient) {
                transient_tx.emplace(scene_, true);
            }
            scene_.removeNodeById(id, keep_children);
        }
        scheduleConsolidatedCompaction();
        {
            std::lock_guard lock(state_mutex_);
            for (const auto& uuid : uuids_to_remove) {
                splat_paths_.erase(uuid);
            }
        }
        for (const core::NodeId selected_id : ids_to_deselect) {
            selection_.removeFromSelection(selected_id);
        }
        if (!ids_to_deselect.empty()) {
            selection_.invalidateNodeMask();
        }

        if (removed_type == core::NodeType::CROPBOX || removed_type == core::NodeType::ELLIPSOID) {
            if (auto* rendering = services().renderingOrNull()) {
                auto settings = rendering->getSettings();
                if (removed_type == core::NodeType::CROPBOX) {
                    settings.show_crop_box = false;
                    settings.use_crop_box = false;
                } else {
                    settings.show_ellipsoid = false;
                    settings.use_ellipsoid = false;
                }
                rendering->updateSettings(settings, DirtyFlag::SPLATS | DirtyFlag::OVERLAY);
            }
        }

        if (removed_selected_crop_volume && scene_.getNodeById(removed_parent_id)) {
            selectNode(removed_parent_id);
        }
        state::PLYRemoved{
            .name = node_name,
            .uuid = removed_uuid,
            .children_kept = keep_children,
            .parent_of_removed = parent_name,
            .from_history = false,
        }
            .emit();

        if (removes_camera_nodes) {
            publishLiveCameraCount();
            // A batch prunes once, after its last removal.
            if (record_history)
                pruneMasksOfRemovedCameras();
        }

        if (scene_.getNodeCount() == 0) {
            struct ScopedUndoableClear {
                bool& flag;
                bool previous;
                explicit ScopedUndoableClear(bool& target, const bool active)
                    : flag(target), previous(target) {
                    if (active)
                        flag = true;
                }
                ~ScopedUndoableClear() { flag = previous; }
            } undoable_clear_guard(undoable_scene_clear_in_progress_, history_before.has_value());
            std::optional<core::Scene::Transaction> transient_tx;
            if (removing_only_transient) {
                transient_tx.emplace(scene_, true);
            }
            if (!replaceScene(trainer_cleared, internal_import)) {
                return std::unexpected("Cannot finish scene reset while the training worker is still stopping");
            }
        }

        if (history_before) {
            const auto after_roots = capture_full_scene
                                         ? scene_.getRootNodes()
                                         : (keep_children ? promoted_children : std::vector<core::NodeId>{});
            pushSceneGraphHistoryEntryByIds(*this, "Delete Node", std::move(*history_before),
                                            after_roots,
                                            history_options);
        }
        retireSplatModelsAsync(std::move(detached_models));
        return {};
    }

    std::expected<void, std::string> SceneManager::removePLYWithResult(std::string name, const bool keep_children) {
        const core::NodeId id = scene_.getNodeIdByName(name);
        if (id == core::NULL_NODE) {
            return {};
        }
        return removeNodeImpl(id, keep_children, HistoryMode::Record);
    }

    size_t SceneManager::publishLiveCameraCount() {
        const size_t count = scene_.getAllCameras().size();
        if (auto* gui = services().guiOrNull()) {
            gui->asyncTasks().setImportNumImages(count);
        } else {
            auto state = app_store().import_overlay_state.get();
            state.num_images = static_cast<std::uint64_t>(count);
            app_store().import_overlay_state.set(std::move(state));
        }
        return count;
    }

    SceneManager::BatchNodeRemovalResult SceneManager::removeNodesWithResult(
        const std::vector<std::string>& names,
        const bool keep_children) {
        std::vector<core::NodeId> ids;
        ids.reserve(names.size());
        for (const auto& name : names) {
            const core::NodeId id = scene_.getNodeIdByName(name);
            if (id == core::NULL_NODE)
                return std::unexpected("Node not found: " + name);
            ids.push_back(id);
        }
        return removeNodesByIdsWithResult(ids, keep_children);
    }

    SceneManager::BatchNodeRemovalResult SceneManager::removeNodesByIdsWithResult(
        const std::vector<core::NodeId>& ids,
        const bool keep_children) {
        std::vector<std::pair<core::NodeId, TrainingRemovalImpact>> planned_removals;
        planned_removals.reserve(ids.size());
        std::unordered_set<core::NodeId> unique_ids;
        unique_ids.reserve(ids.size());

        for (const core::NodeId id : ids) {
            if (id == core::NULL_NODE || !scene_.getNodeById(id))
                return std::unexpected("Node not found: " + std::to_string(id));
            if (!unique_ids.insert(id).second)
                return std::unexpected("Duplicate node id: " + std::to_string(id));
        }

        for (const core::NodeId id : ids) {
            bool covered_by_selected_ancestor = false;
            for (auto parent_id = scene_.getNodeById(id)->parent_id;
                 parent_id != core::NULL_NODE;) {
                if (unique_ids.contains(parent_id)) {
                    covered_by_selected_ancestor = true;
                    break;
                }
                const auto* parent = scene_.getNodeById(parent_id);
                if (!parent)
                    break;
                parent_id = parent->parent_id;
            }
            if (covered_by_selected_ancestor)
                continue;
            const auto impact = classifyTrainingRemovalImpact(id);
            if (const auto result = validateNodeRemoval(id, impact); !result) {
                return result;
            }
            planned_removals.emplace_back(id, impact);
        }

        if (std::ranges::all_of(planned_removals, [&](const auto& planned) {
                return isTransientSubtree(scene_, planned.first);
            })) {
            for (const auto& [id, impact] : planned_removals) {
                if (const auto result = removeNodeImpl(id, keep_children, HistoryMode::Skip, impact); !result) {
                    return result;
                }
            }
            return {};
        }

        std::vector<core::Uuid> payload_uuids;
        for (const auto& [id, impact] : planned_removals) {
            (void)impact;
            if (keep_children) {
                payload_uuids.push_back(scene_.getNodeById(id)->uuid);
            } else {
                collectSubtreeUuids(scene_, id, payload_uuids);
            }
        }
        if (auto* gui = services().guiOrNull(); payload_uuids.size() == scene_.getNodeCount() && gui) {
            std::vector<core::Uuid> planned_uuids;
            planned_uuids.reserve(planned_removals.size());
            for (const auto& [id, impact] : planned_removals) {
                (void)impact;
                if (const auto* n = scene_.getNodeById(id))
                    planned_uuids.push_back(n->uuid);
            }
            auto expected_payload_uuids = payload_uuids;
            std::ranges::sort(expected_payload_uuids, {}, &core::Uuid::bytes);
            if (gui->asyncTasks().deferSceneReplacement([this, planned_uuids = std::move(planned_uuids),
                                                         expected_payload_uuids = std::move(expected_payload_uuids),
                                                         keep_children] {
                    std::vector<core::NodeId> live_ids;
                    live_ids.reserve(planned_uuids.size());
                    std::unordered_set<core::NodeId> live_id_set;
                    live_id_set.reserve(planned_uuids.size());
                    std::vector<core::Uuid> live_payload_uuids;
                    live_payload_uuids.reserve(expected_payload_uuids.size());
                    for (const auto& uuid : planned_uuids) {
                        const auto* n = scene_.getNodeByUuid(uuid);
                        if (!n)
                            return;
                        live_ids.push_back(n->id);
                        live_id_set.insert(n->id);
                        if (keep_children) {
                            live_payload_uuids.push_back(n->uuid);
                        } else {
                            collectSubtreeUuids(scene_, n->id, live_payload_uuids);
                        }
                    }
                    for (const core::NodeId id : live_ids) {
                        for (auto parent_id = scene_.getNodeById(id)->parent_id;
                             parent_id != core::NULL_NODE;) {
                            if (live_id_set.contains(parent_id))
                                return;
                            const auto* parent = scene_.getNodeById(parent_id);
                            if (!parent)
                                break;
                            parent_id = parent->parent_id;
                        }
                    }
                    std::ranges::sort(live_payload_uuids, {}, &core::Uuid::bytes);
                    if (live_payload_uuids != expected_payload_uuids)
                        return;
                    if (!live_ids.empty()) {
                        if (const auto result = removeNodesByIdsWithResult(live_ids, keep_children); !result)
                            LOG_ERROR("Deferred node removal failed: {}", result.error());
                    }
                })) {
                return {};
            }
        }
        auto history_options = sceneGraphCaptureOptions(true, true);
        history_options.scoped_topology = true;
        history_options.payload_uuids = std::move(payload_uuids);
        const bool preserve_node_ids = planned_removals.size() == 1 &&
                                       scene_.getNodeById(planned_removals.front().first)->type ==
                                           core::NodeType::CAMERA;
        history_options.preserve_node_ids = preserve_node_ids;
        auto history_before = op::SceneGraphPatchEntry::captureStateByIds(
            *this, scene_.getRootNodes(), history_options);

        const bool removes_cameras = std::ranges::any_of(planned_removals, [&](const auto& planned) {
            return keep_children ? scene_.getNodeById(planned.first)->type == core::NodeType::CAMERA
                                 : subtreeHasCamera(scene_, planned.first);
        });
        BatchNodeRemovalResult removal;
        op::TransactionGuard transaction("Delete Nodes");
        {
            struct ScopedUndoableClear {
                bool& flag;
                bool previous;
                ScopedUndoableClear(bool& target, const bool active) : flag(target), previous(target) {
                    if (active)
                        flag = true;
                }
                ~ScopedUndoableClear() { flag = previous; }
            } undoable_clear_guard(undoable_scene_clear_in_progress_, true);
            for (const auto& [id, impact] : planned_removals) {
                removal = removeNodeImpl(id, keep_children, HistoryMode::Skip, impact);
                if (!removal)
                    break;
            }
        }
        if (removes_cameras)
            pruneMasksOfRemovedCameras();
        if (!removal)
            return removal;
        transaction.commit();
        pushSceneGraphHistoryEntryByIds(
            *this, "Delete Nodes", std::move(history_before), scene_.getRootNodes(), history_options);
        return {};
    }

    SceneManager::DisabledCameraRemovalResult SceneManager::removeDisabledCamerasWithResult(
        const core::NodeId camera_group_id) {
        const auto* const group = scene_.getNodeById(camera_group_id);
        if (!group)
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::NotFound,
                .domain = lfs::ErrorDomain::App,
                .user_message = "Camera group not found",
                .detection = LFS_SOURCE_SITE_CURRENT()});
        if (group->type != core::NodeType::CAMERA_GROUP)
            return lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::App,
                .user_message = "Node is not a camera group",
                .detection = LFS_SOURCE_SITE_CURRENT()});

        std::vector<core::NodeId> disabled_camera_ids;
        disabled_camera_ids.reserve(group->children.size());
        for (const core::NodeId child_id : group->children) {
            const auto* const child = scene_.getNodeById(child_id);
            if (child && child->type == core::NodeType::CAMERA && !child->training_enabled)
                disabled_camera_ids.push_back(child_id);
        }
        if (disabled_camera_ids.empty())
            return 0;

        auto result = removeNodesByIdsWithResult(disabled_camera_ids, false);
        if (!result) {
            const auto removal = lfs::from_legacy_expected<void>(
                std::move(result), lfs::LegacyErrorContext{
                                       .code = lfs::ErrorCode::FailedPrecondition,
                                       .domain = lfs::ErrorDomain::App,
                                       .operation = "Remove disabled cameras",
                                       .source = LFS_SOURCE_SITE_CURRENT()});
            return removal.error();
        }
        return disabled_camera_ids.size();
    }

    namespace {
        lfs::Error cameraTrainingMaskError(const lfs::ErrorCode code, std::string message) {
            return lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::App,
                .user_message = std::move(message),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }

        std::optional<lfs::Error> cameraTrainingMaskThreadError(const SceneManager& manager) {
            auto* const gui = services().sceneOrNull() == &manager ? services().guiOrNull() : nullptr;
            auto* const viewer = gui ? gui->getViewer() : nullptr;
            if (!viewer || viewer->isOnViewerThread())
                return std::nullopt;
            return cameraTrainingMaskError(
                lfs::ErrorCode::FailedPrecondition,
                LOC("scene.camera_training_viewer_thread"));
        }

        std::optional<lfs::Error> validateCameraTrainingFlags(
            const core::Scene& scene,
            const std::span<const core::Scene::CameraTrainingFlag> flags) {
            const auto valid = scene.validateCameraTrainingFlags(flags);
            if (valid)
                return std::nullopt;
            switch (valid.error()) {
            case core::Scene::CameraTrainingMaskError::DuplicateCamera:
                return cameraTrainingMaskError(
                    lfs::ErrorCode::InvalidArgument,
                    LOC("scene.camera_training_duplicate_camera"));
            case core::Scene::CameraTrainingMaskError::InvalidCamera:
                return cameraTrainingMaskError(
                    lfs::ErrorCode::NotFound,
                    LOC("scene.camera_training_invalid_camera"));
            case core::Scene::CameraTrainingMaskError::ExternalPreview:
                return cameraTrainingMaskError(
                    lfs::ErrorCode::FailedPrecondition,
                    LOC("scene.camera_training_external_camera"));
            }
            return cameraTrainingMaskError(
                lfs::ErrorCode::InvalidArgument,
                LOC("scene.camera_training_invalid_camera"));
        }

        std::optional<lfs::Error> cameraTrainingStartingError(const SceneManager& manager) {
            const auto* const trainer = manager.getTrainerManager();
            if (!trainer || trainer->getState() != TrainingState::Starting)
                return std::nullopt;
            return cameraTrainingMaskError(
                lfs::ErrorCode::FailedPrecondition,
                LOC("scene.camera_training_starting_blocked"));
        }

        std::vector<op::CameraTrainingFlagDiff> captureCameraTrainingDiffs(
            const core::Scene& scene,
            const std::span<const core::Scene::CameraTrainingFlag> flags) {
            std::vector<op::CameraTrainingFlagDiff> diffs;
            diffs.reserve(flags.size());
            for (const auto& flag : flags) {
                const auto* const node = scene.getNodeById(flag.camera_id);
                if (node->training_enabled == flag.enabled)
                    continue;
                diffs.push_back({
                    .camera_uuid = node->uuid,
                    .before = node->training_enabled,
                    .after = flag.enabled,
                });
            }
            return diffs;
        }

        ParameterManager::StepScheduleEligibility captureCameraTrainingScheduleEligibility(
            const core::Scene& scene,
            const ParameterManager& parameters,
            const bool temporal,
            const std::span<const core::Scene::CameraTrainingFlag> overrides = {}) {
            const bool effective_undistort = !temporal && parameters.copyActiveParams().undistort;
            if (temporal) {
                const size_t view_count = scene.getProspectiveTrainingViewCount(false, overrides);
                auto times = scene.getProspectiveTrainingCaptureTimes(overrides);
                std::optional<size_t> count;
                if (times && view_count > 0 && !times->empty())
                    count = times->size();
                return {
                    .temporal = true,
                    .undistort = false,
                    .effective_count = count,
                };
            }
            const size_t view_count = scene.getProspectiveTrainingViewCount(effective_undistort, overrides);
            return {
                .temporal = false,
                .undistort = effective_undistort,
                .effective_count = view_count > 0 ? std::optional<size_t>(view_count) : std::nullopt,
            };
        }
    } // namespace

    SceneManager::CameraTrainingCommitResult SceneManager::setCameraTrainingFlagsWithHistory(
        const std::span<const core::Scene::CameraTrainingFlag> flags) {
        return commitCameraTrainingFlags(flags, true, true);
    }

    SceneManager::CameraTrainingCommitResult SceneManager::commitCameraTrainingFlags(
        const std::span<const core::Scene::CameraTrainingFlag> flags,
        const bool prepare_schedule, const bool record_history) {
        if (auto error = cameraTrainingMaskThreadError(*this))
            return std::move(*error);
        if (auto error = cameraTrainingStartingError(*this))
            return std::move(*error);
        if (auto error = validateCameraTrainingFlags(scene_, flags))
            return std::move(*error);

        auto diffs = captureCameraTrainingDiffs(scene_, flags);
        if (diffs.empty())
            return CameraTrainingCommitOutcome::NoChange;

        auto* const parameters = services().paramsOrNull();
        auto* const trainer = getTrainerManager();
        const bool temporal = trainer && trainer->isTemporalTraining();
        std::optional<ParameterManager::StepScheduleState> before_schedule;
        std::optional<ParameterManager::StepScheduleEligibility> before_eligibility;
        if (record_history && parameters && parameters->isLoaded()) {
            before_schedule = parameters->captureStepScheduleState();
            before_eligibility = captureCameraTrainingScheduleEligibility(scene_, *parameters, temporal);
        }

        if (prepare_schedule) {
            if (trainer) {
                bool prepared = false;
                for (int attempt = 0; attempt < 3; ++attempt) {
                    auto schedule = trainer->prepareTrainingScheduleForMask(flags, true);
                    if (schedule.outcome() == AutoSchedulePolicy::Outcome::Failed) {
                        return cameraTrainingMaskError(
                            lfs::ErrorCode::InvalidArgument,
                            schedule.error());
                    }
                    if (schedule.outcome() == AutoSchedulePolicy::Outcome::Stale)
                        continue;
                    if (schedule.outcome() == AutoSchedulePolicy::Outcome::Applied) {
                        const auto result = trainer->commitPreparedTrainingSchedule(std::move(schedule));
                        if (result.outcome == AutoSchedulePolicy::Outcome::Stale)
                            continue;
                        if (result.failed()) {
                            return cameraTrainingMaskError(
                                lfs::ErrorCode::InvalidArgument,
                                result.error);
                        }
                    }
                    prepared = true;
                    break;
                }
                if (!prepared) {
                    return cameraTrainingMaskError(
                        lfs::ErrorCode::FailedPrecondition,
                        LOC("scene.camera_training_schedule_changed"));
                }
            }
        }

        {
            core::Scene::Transaction transaction(scene_);
            const auto changed = scene_.setCameraTrainingFlags(flags);
            if (!changed) {
                return cameraTrainingMaskError(
                    lfs::ErrorCode::FailedPrecondition,
                    LOC("scene.camera_training_commit_failed"));
            }
        }

        if (record_history) {
            std::optional<op::CameraTrainingScheduleDiff> schedule_diff;
            if (before_schedule && before_eligibility && parameters && parameters->isLoaded()) {
                auto after_schedule = parameters->captureStepScheduleState();
                if (after_schedule != *before_schedule) {
                    schedule_diff.emplace(op::CameraTrainingScheduleDiff{
                        .before = std::move(*before_schedule),
                        .after = std::move(after_schedule),
                        .before_eligibility = *before_eligibility,
                        .after_eligibility =
                            captureCameraTrainingScheduleEligibility(scene_, *parameters, temporal),
                    });
                }
            }
            op::undoHistory().push(std::make_unique<op::CameraTrainingMaskEntry>(
                *this, LOC("scene.camera_selection"), std::move(diffs),
                std::move(schedule_diff)));
        }
        return CameraTrainingCommitOutcome::Changed;
    }

    SceneManager::CameraTrainingCommitResult SceneManager::setCameraGroupTrainingSelectionWithHistory(
        const core::NodeId camera_group_id,
        const std::unordered_set<core::NodeId>& enabled_camera_ids) {
        if (auto error = cameraTrainingMaskThreadError(*this))
            return std::move(*error);
        if (auto error = cameraTrainingStartingError(*this))
            return std::move(*error);
        const auto* const group = scene_.getNodeById(camera_group_id);
        if (!group || group->type != core::NodeType::CAMERA_GROUP) {
            return cameraTrainingMaskError(
                lfs::ErrorCode::InvalidArgument,
                LOC("scene.camera_training_invalid_group"));
        }
        if (group->isExternalPreview()) {
            return cameraTrainingMaskError(
                lfs::ErrorCode::FailedPrecondition,
                LOC("scene.camera_training_external_group"));
        }

        std::vector<core::Scene::CameraTrainingFlag> flags;
        flags.reserve(group->children.size());
        for (const auto child_id : group->children) {
            const auto* const child = scene_.getNodeById(child_id);
            if (!child || child->type != core::NodeType::CAMERA)
                continue;
            flags.push_back({
                .camera_id = child_id,
                .enabled = enabled_camera_ids.contains(child_id),
            });
        }
        return commitCameraTrainingFlags(flags, true, true);
    }

    SceneManager::CameraTrainingCommitResult SceneManager::setCameraTrainingEnabledWithHistory(
        const core::NodeId camera_id, const bool enabled) {
        if (auto error = cameraTrainingMaskThreadError(*this))
            return std::move(*error);
        if (auto error = cameraTrainingStartingError(*this))
            return std::move(*error);
        const auto* const camera = scene_.getNodeById(camera_id);
        if (!camera || camera->type != core::NodeType::CAMERA) {
            return cameraTrainingMaskError(
                lfs::ErrorCode::NotFound,
                LOC("scene.camera_training_invalid_camera"));
        }
        if (camera->isExternalPreview()) {
            return cameraTrainingMaskError(
                lfs::ErrorCode::FailedPrecondition,
                LOC("scene.camera_training_external_camera"));
        }

        const auto flags = scene_.getCameraTrainingToggleFlags(camera_id, enabled);
        return commitCameraTrainingFlags(flags, false, true);
    }

    SceneManager::CameraTrainingCommitResult SceneManager::restoreCameraTrainingFlagsFromHistory(
        const std::span<const core::Scene::CameraTrainingFlag> flags,
        const ParameterManager::StepScheduleState* const expected_schedule,
        const ParameterManager::StepScheduleState* const target_schedule,
        const ParameterManager::StepScheduleEligibility* const target_eligibility) {
        if (auto error = cameraTrainingMaskThreadError(*this))
            return std::move(*error);
        if (auto error = cameraTrainingStartingError(*this))
            return std::move(*error);
        if (auto error = validateCameraTrainingFlags(scene_, flags))
            return std::move(*error);

        const auto diffs = captureCameraTrainingDiffs(scene_, flags);
        if (diffs.empty())
            return CameraTrainingCommitOutcome::NoChange;

        auto* const trainer = getTrainerManager();
        auto* const parameters = services().paramsOrNull();
        const bool temporal = trainer && trainer->isTemporalTraining();
        const bool exact_schedule_restore =
            expected_schedule && target_schedule && target_eligibility &&
            target_eligibility->effective_count.has_value() &&
            *expected_schedule != *target_schedule &&
            trainer && trainer->isDatasetEditable() &&
            trainer->autoScheduleLocked() &&
            parameters && parameters->isLoaded() &&
            (temporal ? !parameters->temporalAutoManual()
                      : !trainer->autoScheduleStaticManualOverride()) &&
            captureCameraTrainingScheduleEligibility(scene_, *parameters, temporal, flags) ==
                *target_eligibility &&
            parameters->canRestoreStepScheduleState(*expected_schedule, *target_schedule);

        if (exact_schedule_restore) {
            auto suspension = trainer->suspendAutoScheduleReconciliation();
            {
                core::Scene::Transaction transaction(scene_);
                const auto changed = scene_.setCameraTrainingFlags(flags);
                if (!changed) {
                    return cameraTrainingMaskError(
                        lfs::ErrorCode::FailedPrecondition,
                        LOC("scene.camera_training_commit_failed"));
                }
            }
            if (parameters->restoreStepScheduleStateIfMatching(*expected_schedule, *target_schedule)) {
                trainer->syncAutoScheduleMarkerToCurrentScene();
            }
            return CameraTrainingCommitOutcome::Changed;
        }
        return commitCameraTrainingFlags(flags, false, false);
    }

    void SceneManager::removePLY(std::string name, const bool keep_children) {
        if (const auto result = removePLYWithResult(std::move(name), keep_children); !result) {
            LOG_WARN("{}", result.error());
        }
    }

    void SceneManager::setPLYVisibility(std::string name, const bool visible) {
        const auto* node = scene_.getNode(name);
        if (!node) {
            return;
        }
        setNodeVisibility(node->id, visible);
    }

    void SceneManager::setNodeVisibility(const core::NodeId id, const bool visible) {
        const auto* node = scene_.getNodeById(id);
        if (!node || static_cast<bool>(node->visible) == visible) {
            return;
        }

        const std::string name = node->name;

        const auto history_before = op::SceneGraphMetadataEntry::captureNodes(*this, {name});
        scene_.setNodeVisibility(id, visible);
        selection_.invalidateNodeMask();

        if (visible) {
            if (const auto* updated = scene_.getNodeById(id))
                syncCropToolRenderSettings(updated);
        }

        pushSceneGraphMetadataHistoryEntry(
            *this,
            "Set Visibility",
            history_before,
            op::SceneGraphMetadataEntry::captureNodes(*this, {name}));
    }

    void SceneManager::setNodeVisibilityTransient(const core::NodeId id, const bool visible) {
        const auto* node = scene_.getNodeById(id);
        if (!node || static_cast<bool>(node->visible) == visible) {
            return;
        }

        scene_.setNodeVisibility(id, visible);
        selection_.invalidateNodeMask();
        if (visible) {
            if (const auto* updated = scene_.getNodeById(id))
                syncCropToolRenderSettings(updated);
        }
        syncCropBoxToRenderSettings();
    }

    bool SceneManager::discardFailedImport(const core::Uuid& uuid) {
        const auto* node = scene_.getNodeByUuid(uuid);
        if (!node)
            return true; // Already removed from this scene.
        if (const auto result = removeNodeImpl(node->id, false, HistoryMode::Skip, classifyTrainingRemovalImpact(node->id), true); !result) {
            LOG_ERROR("Could not discard failed import: {}", result.error());
            return false;
        }
        scene_.discardUnconsolidatedModelCache();
        core::Tensor::trim_memory_pool();
        return scene_.getNodeByUuid(uuid) == nullptr;
    }

    void SceneManager::removeNode(const core::NodeId id, const bool keep_children) {
        if (id == core::NULL_NODE) {
            return;
        }
        if (const auto result = removeNodeWithResult(id, keep_children); !result) {
            LOG_WARN("{}", result.error());
        }
    }

    std::expected<void, std::string> SceneManager::removeNodeWithResult(const core::NodeId id, const bool keep_children) {
        if (id == core::NULL_NODE) {
            return {};
        }
        return removeNodeImpl(id, keep_children, HistoryMode::RecordFull);
    }

    // ========== Node Selection ==========

    void SceneManager::selectNode(const std::string& name) {
        const core::NodeId id = scene_.getNodeIdByName(name);
        selectNode(id);
    }

    void SceneManager::selectNode(const core::NodeId id, uint32_t* import_selection_generation) {
        const auto* node = scene_.getNodeById(id);
        if (!node)
            return;
        if (selection_.selectedNodeCount() == 1 && selection_.isNodeSelected(id))
            return;

        if (const auto& preview = modifier_manager_->previewState();
            preview && preview->target != scene_.getNodeUuid(id))
            modifier_manager_->previewClear();

        selection_.selectNode(id);
        if (import_selection_generation)
            *import_selection_generation = selection_.generation();

        syncCropToolRenderSettings(node);
        python::invalidate_poll_caches(1);

        ui::NodeSelected{
            .path = node->name,
            .type = sceneNodeUiType(node->type),
            .metadata = {
                {"name", node->name},
                {"gaussians", std::to_string(scene_.effectiveModel(*node) ? scene_.effectiveModel(*node)->size() : 0)},
                {"visible", node->visible ? "true" : "false"}}}
            .emit();
    }

    void SceneManager::selectNodes(const std::vector<std::string>& names) {
        std::vector<core::NodeId> ids;
        ids.reserve(names.size());
        for (const auto& name : names) {
            const core::NodeId id = scene_.getNodeIdByName(name);
            if (id != core::NULL_NODE)
                ids.push_back(id);
        }
        selectNodesById(ids);
    }

    void SceneManager::selectNodesById(const std::vector<core::NodeId>& ids) {
        for (const core::NodeId id : ids) {
            if (!scene_.getNodeById(id))
                return;
        }
        {
            std::shared_lock lock(selection_.mutex());
            const auto& current = selection_.selectedNodeIds();
            if (current.size() == ids.size() &&
                std::all_of(ids.begin(), ids.end(),
                            [&](core::NodeId id) { return current.contains(id); }))
                return;
        }

        if (const auto& preview = modifier_manager_->previewState();
            preview && (ids.size() != 1 || preview->target != scene_.getNodeUuid(ids.front())))
            modifier_manager_->previewClear();
        selection_.selectNodes(ids);
        python::invalidate_poll_caches(1);
    }

    void SceneManager::addToSelection(const std::string& name) {
        const core::NodeId id = scene_.getNodeIdByName(name);
        addToSelection(id);
    }

    void SceneManager::addToSelection(const core::NodeId id) {
        if (!scene_.getNodeById(id))
            return;
        if (selection_.isNodeSelected(id))
            return;
        selection_.addToSelection(id);
        python::invalidate_poll_caches(1);
    }

    void SceneManager::removeFromSelection(const std::string& name) {
        const core::NodeId id = scene_.getNodeIdByName(name);
        removeFromSelection(id);
    }

    void SceneManager::removeFromSelection(const core::NodeId id) {
        if (!scene_.getNodeById(id))
            return;
        if (!selection_.isNodeSelected(id))
            return;
        selection_.removeFromSelection(id);
        python::invalidate_poll_caches(1);
    }

    void SceneManager::clearSelection() {
        selection_.clearNodeSelection();
        python::invalidate_poll_caches(1);
        if (auto* rm = services().renderingOrNull())
            rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        LOG_TRACE("Cleared node selection");
    }

    void SceneManager::invalidateNodeSelectionMask() {
        selection_.invalidateNodeMask();
    }

    std::string SceneManager::getSelectedNodeName() const {
        std::shared_lock lock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return "";
        const auto* node = scene_.getNodeById(*ids.begin());
        return node ? node->name : "";
    }

    std::vector<std::string> SceneManager::getSelectedNodeNames() const {
        std::shared_lock lock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        std::vector<std::string> names;
        names.reserve(ids.size());
        for (const auto id : ids) {
            const auto* node = scene_.getNodeById(id);
            if (node)
                names.push_back(node->name);
        }
        return names;
    }

    std::vector<core::NodeId> SceneManager::getSelectedNodeIds() const {
        std::shared_lock lock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        std::vector<core::NodeId> valid_ids;
        valid_ids.reserve(ids.size());
        for (const auto id : ids) {
            if (scene_.getNodeById(id))
                valid_ids.push_back(id);
        }
        return valid_ids;
    }

    bool SceneManager::hasSelectedNode() const {
        std::shared_lock lock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        for (const auto id : ids) {
            if (scene_.getNodeById(id) != nullptr)
                return true;
        }
        return false;
    }

    core::NodeType SceneManager::getSelectedNodeType() const {
        std::shared_lock lock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return core::NodeType::SPLAT;
        const auto* node = scene_.getNodeById(*ids.begin());
        return node ? node->type : core::NodeType::SPLAT;
    }

    std::vector<bool> SceneManager::getSelectedNodeMask() const {
        return selection_.getNodeMask(scene_);
    }

    int SceneManager::getSelectedCameraUid() const {
        std::shared_lock lock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.size() != 1)
            return -1;
        const auto* node = scene_.getNodeById(*ids.begin());
        if (node && node->type == core::NodeType::CAMERA)
            return node->camera_uid;
        return -1;
    }

    namespace {
        constexpr size_t MESH_CPU_CACHE_BUDGET_BYTES = size_t{256} * 1024 * 1024;

        struct MeshBvhNode {
            glm::vec3 aabb_min{0.0f};
            uint32_t left_or_first = 0; // internal: left child (right = left + 1); leaf: offset in prim_indices
            glm::vec3 aabb_max{0.0f};
            uint32_t count = 0; // 0 = internal node; > 0 = leaf triangle count
        };

        // NaN-free slab AABB ray intersection supporting axis-aligned orthographic rays
        // (zero direction components) and [min_t, max_t] interval pruning.
        [[nodiscard]] bool rayAABBEntry(const glm::vec3& origin, const glm::vec3& dir,
                                        const glm::vec3& aabb_min, const glm::vec3& aabb_max,
                                        const float min_t, const float max_t, float& t_entry_out) {
            float t_min = min_t;
            float t_max = max_t;
            for (int axis = 0; axis < 3; ++axis) {
                const float d = dir[axis];
                const float o = origin[axis];
                const float lo = aabb_min[axis];
                const float hi = aabb_max[axis];
                if (std::abs(d) <= 1e-12f) {
                    if (o < lo || o > hi) {
                        return false;
                    }
                    continue;
                }
                const float inv_d = 1.0f / d;
                float t0 = (lo - o) * inv_d;
                float t1 = (hi - o) * inv_d;
                if (t0 > t1) {
                    std::swap(t0, t1);
                }
                t_min = std::max(t_min, t0);
                t_max = std::min(t_max, t1);
                if (t_min > t_max) {
                    return false;
                }
            }
            t_entry_out = t_min;
            return true;
        }

        // Möller-Trumbore ray-triangle intersection, returns distance or -1
        float rayTriangleIntersect(const glm::vec3& origin, const glm::vec3& dir,
                                   const glm::vec3& v0, const glm::vec3& v1, const glm::vec3& v2) {
            constexpr float EPS = 1e-7f;
            const glm::vec3 e1 = v1 - v0;
            const glm::vec3 e2 = v2 - v0;
            const glm::vec3 h = glm::cross(dir, e2);
            const float a = glm::dot(e1, h);
            if (a > -EPS && a < EPS)
                return -1.0f;

            const float f = 1.0f / a;
            const glm::vec3 s = origin - v0;
            const float u = f * glm::dot(s, h);
            if (u < 0.0f || u > 1.0f)
                return -1.0f;

            const glm::vec3 q = glm::cross(s, e1);
            const float v = f * glm::dot(dir, q);
            if (v < 0.0f || u + v > 1.0f)
                return -1.0f;

            const float t = f * glm::dot(e2, q);
            return t > EPS ? t : -1.0f;
        }

        struct MeshBvh {
            static constexpr uint32_t kLeafMaxTris = 4;
            std::vector<MeshBvhNode> nodes;
            std::vector<int32_t> prim_indices;

            [[nodiscard]] size_t memoryBytes() const {
                return nodes.capacity() * sizeof(MeshBvhNode) + prim_indices.capacity() * sizeof(int32_t);
            }

            [[nodiscard]] static std::shared_ptr<const MeshBvh> build(const core::Tensor& verts_cpu,
                                                                      const core::Tensor& idx_cpu) {
                if (!verts_cpu.is_valid() || !idx_cpu.is_valid() ||
                    verts_cpu.size(0) == 0 || idx_cpu.size(0) == 0) {
                    return nullptr;
                }
                const int64_t nv = verts_cpu.size(0);
                const int64_t nf = idx_cpu.size(0);
                const float* const vp = verts_cpu.ptr<float>();
                const int32_t* const ip = idx_cpu.ptr<int32_t>();

                struct PrimInfo {
                    glm::vec3 bmin;
                    glm::vec3 bmax;
                    glm::vec3 centroid;
                    int32_t face;
                };
                std::vector<PrimInfo> prims;
                prims.reserve(static_cast<size_t>(nf));
                for (int64_t f = 0; f < nf; ++f) {
                    const int32_t i0 = ip[f * 3 + 0];
                    const int32_t i1 = ip[f * 3 + 1];
                    const int32_t i2 = ip[f * 3 + 2];
                    if (i0 < 0 || i0 >= nv || i1 < 0 || i1 >= nv || i2 < 0 || i2 >= nv) {
                        continue;
                    }
                    const glm::vec3 v0(vp[i0 * 3 + 0], vp[i0 * 3 + 1], vp[i0 * 3 + 2]);
                    const glm::vec3 v1(vp[i1 * 3 + 0], vp[i1 * 3 + 1], vp[i1 * 3 + 2]);
                    const glm::vec3 v2(vp[i2 * 3 + 0], vp[i2 * 3 + 1], vp[i2 * 3 + 2]);
                    const glm::vec3 bmin = glm::min(v0, glm::min(v1, v2));
                    const glm::vec3 bmax = glm::max(v0, glm::max(v1, v2));
                    prims.push_back({bmin, bmax, (bmin + bmax) * 0.5f, static_cast<int32_t>(f)});
                }
                if (prims.empty()) {
                    return nullptr;
                }

                auto bvh = std::make_shared<MeshBvh>();
                bvh->nodes.reserve(std::min<size_t>(prims.size() * 2, prims.size() + 1024));
                bvh->prim_indices.reserve(prims.size());
                bvh->nodes.push_back({});

                const auto build_node = [&](auto&& self, const uint32_t node_idx,
                                            const size_t begin, const size_t end) -> void {
                    glm::vec3 bmin(std::numeric_limits<float>::max());
                    glm::vec3 bmax(std::numeric_limits<float>::lowest());
                    glm::vec3 cmin(std::numeric_limits<float>::max());
                    glm::vec3 cmax(std::numeric_limits<float>::lowest());
                    for (size_t i = begin; i < end; ++i) {
                        bmin = glm::min(bmin, prims[i].bmin);
                        bmax = glm::max(bmax, prims[i].bmax);
                        cmin = glm::min(cmin, prims[i].centroid);
                        cmax = glm::max(cmax, prims[i].centroid);
                    }
                    bvh->nodes[node_idx].aabb_min = bmin;
                    bvh->nodes[node_idx].aabb_max = bmax;

                    const size_t count = end - begin;
                    if (count <= kLeafMaxTris) {
                        bvh->nodes[node_idx].left_or_first = static_cast<uint32_t>(bvh->prim_indices.size());
                        bvh->nodes[node_idx].count = static_cast<uint32_t>(count);
                        for (size_t i = begin; i < end; ++i) {
                            bvh->prim_indices.push_back(prims[i].face);
                        }
                        return;
                    }

                    const glm::vec3 cextent = cmax - cmin;
                    int axis = 0;
                    if (cextent.y > cextent.x)
                        axis = 1;
                    if (cextent.z > cextent[axis])
                        axis = 2;

                    size_t mid = begin + count / 2;
                    if (cextent[axis] > 1e-7f) {
                        const float split = 0.5f * (cmin[axis] + cmax[axis]);
                        const auto it = std::partition(
                            prims.begin() + static_cast<ptrdiff_t>(begin),
                            prims.begin() + static_cast<ptrdiff_t>(end),
                            [axis, split](const PrimInfo& p) { return p.centroid[axis] < split; });
                        mid = static_cast<size_t>(it - prims.begin());
                    }
                    if (mid == begin || mid == end) {
                        mid = begin + count / 2;
                        std::nth_element(
                            prims.begin() + static_cast<ptrdiff_t>(begin),
                            prims.begin() + static_cast<ptrdiff_t>(mid),
                            prims.begin() + static_cast<ptrdiff_t>(end),
                            [axis](const PrimInfo& a, const PrimInfo& b) {
                                return a.centroid[axis] < b.centroid[axis];
                            });
                    }

                    const uint32_t left_idx = static_cast<uint32_t>(bvh->nodes.size());
                    bvh->nodes.push_back({});
                    bvh->nodes.push_back({});
                    bvh->nodes[node_idx].left_or_first = left_idx;
                    bvh->nodes[node_idx].count = 0;

                    self(self, left_idx, begin, mid);
                    self(self, left_idx + 1, mid, end);
                };

                build_node(build_node, 0, 0, prims.size());
                bvh->nodes.shrink_to_fit();
                bvh->prim_indices.shrink_to_fit();
                return bvh;
            }

            [[nodiscard]] float rayIntersect(const core::Tensor& verts_cpu,
                                             const core::Tensor& idx_cpu,
                                             const glm::vec3& origin,
                                             const glm::vec3& dir,
                                             const float min_t = 0.0f,
                                             const float max_t = std::numeric_limits<float>::max()) const {
                if (nodes.empty() || !verts_cpu.is_valid() || !idx_cpu.is_valid() || max_t < min_t) {
                    return -1.0f;
                }
                const float* const vp = verts_cpu.ptr<float>();
                const int32_t* const ip = idx_cpu.ptr<int32_t>();

                float closest = max_t;
                bool found_hit = false;
                float root_t = 0.0f;
                if (!rayAABBEntry(origin, dir, nodes[0].aabb_min, nodes[0].aabb_max, min_t, closest, root_t)) {
                    return -1.0f;
                }

                struct StackEntry {
                    uint32_t node;
                    float t_entry;
                };
                std::array<StackEntry, 64> fixed_stack{};
                std::vector<StackEntry> overflow_stack;
                size_t sp = 0;
                const auto push_entry = [&](const StackEntry entry) {
                    if (sp < fixed_stack.size()) {
                        fixed_stack[sp++] = entry;
                    } else {
                        overflow_stack.push_back(entry);
                    }
                };
                const auto pop_entry = [&]() -> StackEntry {
                    if (!overflow_stack.empty()) {
                        const StackEntry e = overflow_stack.back();
                        overflow_stack.pop_back();
                        return e;
                    }
                    return fixed_stack[--sp];
                };

                push_entry({0u, root_t});
                while (sp > 0 || !overflow_stack.empty()) {
                    const StackEntry current = pop_entry();
                    if (current.t_entry > closest || (found_hit && current.t_entry >= closest)) {
                        continue;
                    }
                    const MeshBvhNode& node = nodes[current.node];
                    if (node.count > 0) {
                        const uint32_t first = node.left_or_first;
                        const uint32_t last = first + node.count;
                        for (uint32_t p = first; p < last; ++p) {
                            const int32_t f = prim_indices[p];
                            const int32_t i0 = ip[f * 3 + 0];
                            const int32_t i1 = ip[f * 3 + 1];
                            const int32_t i2 = ip[f * 3 + 2];
                            const glm::vec3 v0(vp[i0 * 3 + 0], vp[i0 * 3 + 1], vp[i0 * 3 + 2]);
                            const glm::vec3 v1(vp[i1 * 3 + 0], vp[i1 * 3 + 1], vp[i1 * 3 + 2]);
                            const glm::vec3 v2(vp[i2 * 3 + 0], vp[i2 * 3 + 1], vp[i2 * 3 + 2]);
                            const float t = rayTriangleIntersect(origin, dir, v0, v1, v2);
                            if (t > 0.0f && t >= min_t && (found_hit ? t < closest : t <= closest)) {
                                closest = t;
                                found_hit = true;
                            }
                        }
                        continue;
                    }

                    const uint32_t left = node.left_or_first;
                    const uint32_t right = left + 1u;
                    float t_left = 0.0f;
                    float t_right = 0.0f;
                    const bool hit_left =
                        rayAABBEntry(origin, dir, nodes[left].aabb_min, nodes[left].aabb_max, min_t, closest, t_left);
                    const bool hit_right =
                        rayAABBEntry(origin, dir, nodes[right].aabb_min, nodes[right].aabb_max, min_t, closest, t_right);
                    if (hit_left && hit_right) {
                        if (t_left <= t_right) {
                            push_entry({right, t_right});
                            push_entry({left, t_left});
                        } else {
                            push_entry({left, t_left});
                            push_entry({right, t_right});
                        }
                    } else if (hit_left) {
                        push_entry({left, t_left});
                    } else if (hit_right) {
                        push_entry({right, t_right});
                    }
                }
                return found_hit ? closest : -1.0f;
            }
        };

        struct CachedMeshCpu {
            std::weak_ptr<const core::MeshData> source;
            uint32_t generation = 0;
            core::Tensor verts_cpu;
            core::Tensor idx_cpu;
            std::shared_ptr<const MeshBvh> bvh;
            glm::vec3 aabb_min{0.0f};
            glm::vec3 aabb_max{0.0f};
            size_t bytes = 0;
            uint64_t last_used = 0;
        };

        struct MeshCpuCache {
            std::mutex mutex;
            std::unordered_map<core::NodeId, CachedMeshCpu> entries;
            size_t cached_bytes = 0;
            uint64_t clock = 0;
        };

        MeshCpuCache& meshCpuCache() {
            static MeshCpuCache cache;
            return cache;
        }

        void eraseMeshCpuCacheEntry(MeshCpuCache& cache,
                                    const std::unordered_map<core::NodeId, CachedMeshCpu>::iterator it) {
            cache.cached_bytes -= std::min(cache.cached_bytes, it->second.bytes);
            cache.entries.erase(it);
        }

        void clearMeshCpuCache() {
            std::unordered_map<core::NodeId, CachedMeshCpu> retired;
            auto& cache = meshCpuCache();
            {
                std::lock_guard lock(cache.mutex);
                retired.swap(cache.entries);
                cache.cached_bytes = 0;
                cache.clock = 0;
            }
        }

        bool rayAABBIntersect(const glm::vec3& origin, const glm::vec3& dir,
                              const glm::vec3& aabb_min, const glm::vec3& aabb_max,
                              float& t_hit_out) {
            float t_enter = -std::numeric_limits<float>::infinity();
            float t_exit = std::numeric_limits<float>::infinity();
            for (int axis = 0; axis < 3; ++axis) {
                const float d = dir[axis];
                const float o = origin[axis];
                const float lo = aabb_min[axis];
                const float hi = aabb_max[axis];
                if (std::abs(d) <= 1e-12f) {
                    if (o < lo || o > hi)
                        return false;
                    continue;
                }
                const float inv_d = 1.0f / d;
                float t0 = (lo - o) * inv_d;
                float t1 = (hi - o) * inv_d;
                if (t0 > t1)
                    std::swap(t0, t1);
                t_enter = std::max(t_enter, t0);
                t_exit = std::min(t_exit, t1);
                if (t_enter > t_exit)
                    return false;
            }
            if (t_exit < 0.0f)
                return false;
            t_hit_out = t_enter >= 0.0f ? t_enter : t_exit;
            return true;
        }

        struct CpuMeshAccessor {
            core::Tensor verts_cpu;
            core::Tensor idx_cpu;
            std::shared_ptr<const MeshBvh> bvh;
            glm::vec3 aabb_min{0.0f};
            glm::vec3 aabb_max{0.0f};

            [[nodiscard]] static size_t estimateCacheBytes(const core::MeshData& mesh) {
                const size_t vertex_bytes = mesh.vertices.bytes();
                const size_t index_bytes =
                    (mesh.indices.is_valid() && mesh.face_count() > 0) ? mesh.indices.bytes() : 0;
                const size_t faces =
                    (mesh.indices.is_valid() && mesh.face_count() > 0) ? static_cast<size_t>(mesh.face_count()) : 0;
                const size_t bvh_bytes = faces * (sizeof(MeshBvhNode) + sizeof(int32_t));
                const size_t logical_bytes = index_bytes > std::numeric_limits<size_t>::max() - vertex_bytes
                                                 ? std::numeric_limits<size_t>::max()
                                                 : vertex_bytes + index_bytes;
                if (logical_bytes > (std::numeric_limits<size_t>::max() - bvh_bytes) / 2) {
                    return std::numeric_limits<size_t>::max();
                }
                return logical_bytes * 2 + bvh_bytes;
            }

            static std::optional<CpuMeshAccessor> from(
                const core::NodeId node_id,
                const std::shared_ptr<const core::MeshData>& mesh,
                const bool allow_uncached_download = true) {
                if (!mesh || !mesh->vertices.is_valid() || mesh->vertex_count() == 0)
                    return std::nullopt;

                const uint32_t source_generation = mesh->generation();
                auto& cache = meshCpuCache();
                {
                    std::lock_guard lock(cache.mutex);
                    const auto it = cache.entries.find(node_id);
                    if (it != cache.entries.end()) {
                        const auto cached_source = it->second.source.lock();
                        if (cached_source.get() == mesh.get() &&
                            it->second.generation == source_generation) {
                            it->second.last_used = ++cache.clock;
                            CpuMeshAccessor accessor;
                            accessor.verts_cpu = it->second.verts_cpu;
                            accessor.idx_cpu = it->second.idx_cpu;
                            accessor.bvh = it->second.bvh;
                            accessor.aabb_min = it->second.aabb_min;
                            accessor.aabb_max = it->second.aabb_max;
                            return accessor;
                        }
                        eraseMeshCpuCacheEntry(cache, it);
                    }
                }

                // Avoid re-downloading oversized meshes that cannot stay cached on every passive hover.
                if (!allow_uncached_download && estimateCacheBytes(*mesh) > MESH_CPU_CACHE_BUDGET_BYTES) {
                    return std::nullopt;
                }

                CpuMeshAccessor a;
                a.verts_cpu = mesh->vertices.to(core::Device::CPU).contiguous();
                if (mesh->indices.is_valid() && mesh->face_count() > 0)
                    a.idx_cpu = mesh->indices.to(core::Device::CPU).contiguous();

                const int64_t nv = a.verts_cpu.size(0);
                a.aabb_min = a.aabb_max = a.vertex(0);
                for (int64_t i = 1; i < nv; ++i) {
                    const glm::vec3 v = a.vertex(i);
                    a.aabb_min = glm::min(a.aabb_min, v);
                    a.aabb_max = glm::max(a.aabb_max, v);
                }

                const size_t vertex_bytes = a.verts_cpu.bytes();
                const size_t index_bytes = a.idx_cpu.is_valid() ? a.idx_cpu.bytes() : 0;
                const size_t logical_bytes = index_bytes > std::numeric_limits<size_t>::max() - vertex_bytes
                                                 ? std::numeric_limits<size_t>::max()
                                                 : vertex_bytes + index_bytes;
                // Pinned size classes round each request to less than twice its
                // logical size. Budget that conservative physical upper bound so
                // allocator rounding cannot exceed the advertised cache ceiling.
                const size_t tensor_cache_bytes = logical_bytes > std::numeric_limits<size_t>::max() / 2
                                                      ? std::numeric_limits<size_t>::max()
                                                      : logical_bytes * 2;

                // Build and cache a BVH whenever the mesh fits inside the CPU cache budget
                // so interactive hover and picking stay O(log F) instead of scanning all faces.
                if (tensor_cache_bytes <= MESH_CPU_CACHE_BUDGET_BYTES &&
                    mesh->generation() == source_generation) {
                    a.bvh = MeshBvh::build(a.verts_cpu, a.idx_cpu);
                    const size_t bvh_bytes = a.bvh ? a.bvh->memoryBytes() : 0;
                    const size_t cache_bytes =
                        bvh_bytes > std::numeric_limits<size_t>::max() - tensor_cache_bytes
                            ? std::numeric_limits<size_t>::max()
                            : tensor_cache_bytes + bvh_bytes;
                    if (cache_bytes <= MESH_CPU_CACHE_BUDGET_BYTES &&
                        mesh->generation() == source_generation) {
                        std::lock_guard lock(cache.mutex);
                        if (mesh->generation() != source_generation) {
                            return a;
                        }
                        if (const auto existing = cache.entries.find(node_id);
                            existing != cache.entries.end()) {
                            eraseMeshCpuCacheEntry(cache, existing);
                        }
                        while (!cache.entries.empty() &&
                               cache_bytes > MESH_CPU_CACHE_BUDGET_BYTES - cache.cached_bytes) {
                            const auto lru = std::min_element(
                                cache.entries.begin(), cache.entries.end(), [](const auto& left, const auto& right) {
                                    return left.second.last_used < right.second.last_used;
                                });
                            eraseMeshCpuCacheEntry(cache, lru);
                        }

                        CachedMeshCpu entry;
                        entry.source = mesh;
                        entry.generation = source_generation;
                        entry.verts_cpu = a.verts_cpu;
                        entry.idx_cpu = a.idx_cpu;
                        entry.bvh = a.bvh;
                        entry.aabb_min = a.aabb_min;
                        entry.aabb_max = a.aabb_max;
                        entry.bytes = cache_bytes;
                        entry.last_used = ++cache.clock;
                        cache.cached_bytes += cache_bytes;
                        cache.entries.emplace(node_id, std::move(entry));
                    }
                }
                return a;
            }

            glm::vec3 vertex(int64_t i) const {
                assert(i >= 0 && static_cast<uint64_t>(i) < verts_cpu.size(0));
                const float* p = verts_cpu.ptr<float>() + i * 3;
                return {p[0], p[1], p[2]};
            }

            void getBounds(glm::vec3& out_min, glm::vec3& out_max) const {
                out_min = aabb_min;
                out_max = aabb_max;
            }

            float rayIntersect(const glm::vec3& origin, const glm::vec3& dir,
                               const float min_t = 0.0f,
                               const float max_t = std::numeric_limits<float>::max()) {
                if (!idx_cpu.is_valid() || max_t < min_t)
                    return -1.0f;
                if (bvh) {
                    return bvh->rayIntersect(verts_cpu, idx_cpu, origin, dir, min_t, max_t);
                }
                auto va = verts_cpu.accessor<float, 2>();
                auto ia = idx_cpu.accessor<int32_t, 2>();
                const int64_t nv = verts_cpu.size(0);
                const int64_t nf = idx_cpu.size(0);
                float closest = max_t;
                bool found_hit = false;
                for (int64_t f = 0; f < nf; ++f) {
                    const int32_t i0 = ia(f, 0);
                    const int32_t i1 = ia(f, 1);
                    const int32_t i2 = ia(f, 2);
                    if (i0 < 0 || i0 >= nv || i1 < 0 || i1 >= nv || i2 < 0 || i2 >= nv)
                        continue;
                    const glm::vec3 v0(va(i0, 0), va(i0, 1), va(i0, 2));
                    const glm::vec3 v1(va(i1, 0), va(i1, 1), va(i1, 2));
                    const glm::vec3 v2(va(i2, 0), va(i2, 1), va(i2, 2));
                    const float t = rayTriangleIntersect(origin, dir, v0, v1, v2);
                    if (t > 0.0f && t >= min_t && (found_hit ? t < closest : t <= closest)) {
                        closest = t;
                        found_hit = true;
                    }
                }
                return found_hit ? closest : -1.0f;
            }
        };
    } // namespace

    std::string SceneManager::pickNodeByRay(
        const glm::vec3& ray_origin, const glm::vec3& ray_dir,
        const std::optional<RayPickScope>& scope,
        const std::optional<RayClipBounds>& clip_bounds) const {
        return closestNodeRayHit(ray_origin, ray_dir, false, true, scope, clip_bounds).first;
    }

    std::optional<glm::vec3> SceneManager::pickMeshPointByRay(
        const glm::vec3& ray_origin, const glm::vec3& ray_dir,
        const bool allow_uncached_download,
        const std::optional<RayPickScope>& scope,
        const std::optional<RayClipBounds>& clip_bounds) const {
        if (glm::dot(ray_dir, ray_dir) == 0.0f)
            return std::nullopt;
        const auto [name, distance] =
            closestNodeRayHit(ray_origin, ray_dir, true, allow_uncached_download, scope, clip_bounds);
        if (name.empty())
            return std::nullopt;
        return ray_origin + glm::normalize(ray_dir) * distance;
    }

    bool SceneManager::computeVisibleMeshWorldBounds(
        glm::vec3& out_min, glm::vec3& out_max,
        const bool allow_uncached_download,
        const std::optional<RayPickScope>& scope) const {
        glm::vec3 total_min(std::numeric_limits<float>::max());
        glm::vec3 total_max(std::numeric_limits<float>::lowest());
        bool found = false;
        for (const auto* node : scene_.getNodes()) {
            if (!node || node->type != core::NodeType::MESH || !node->mesh ||
                !scene_.isNodeEffectivelyVisible(node->id)) {
                continue;
            }
            if (scope && !scope->allows(node->id)) {
                continue;
            }
            const auto accessor = CpuMeshAccessor::from(node->id, node->mesh, allow_uncached_download);
            if (!accessor) {
                continue;
            }
            glm::vec3 local_min(0.0f);
            glm::vec3 local_max(0.0f);
            accessor->getBounds(local_min, local_max);
            glm::mat4 local_to_world = scene_coords::nodeVisualizerWorldTransform(scene_, node->id);
            if (scope) {
                local_to_world = scope->applyTransformOverride(node->id, local_to_world);
            }
            for (int corner = 0; corner < 8; ++corner) {
                const glm::vec3 local{
                    (corner & 1) ? local_max.x : local_min.x,
                    (corner & 2) ? local_max.y : local_min.y,
                    (corner & 4) ? local_max.z : local_min.z};
                const glm::vec3 world = glm::vec3(local_to_world * glm::vec4(local, 1.0f));
                total_min = glm::min(total_min, world);
                total_max = glm::max(total_max, world);
            }
            found = true;
        }
        if (!found) {
            return false;
        }
        out_min = total_min;
        out_max = total_max;
        return true;
    }

    std::pair<std::string, float> SceneManager::closestNodeRayHit(
        const glm::vec3& ray_origin, const glm::vec3& ray_dir, bool mesh_only,
        const bool allow_uncached_download,
        const std::optional<RayPickScope>& scope,
        const std::optional<RayClipBounds>& clip_bounds) const {
        const float dir_len_sq = glm::dot(ray_dir, ray_dir);
        if (dir_len_sq <= 0.0f) {
            return {{}, std::numeric_limits<float>::max()};
        }
        const glm::vec3 ray_dir_unit = ray_dir / std::sqrt(dir_len_sq);
        float min_ray_dist = 0.0f;
        float max_ray_dist = std::numeric_limits<float>::max();
        if (clip_bounds) {
            const float cos_theta = glm::dot(ray_dir_unit, clip_bounds->camera_forward);
            const float origin_depth = glm::dot(ray_origin - clip_bounds->camera_position, clip_bounds->camera_forward);
            if (std::abs(cos_theta) <= 1e-6f) {
                if (origin_depth < clip_bounds->near_clip || origin_depth > clip_bounds->far_clip) {
                    return {{}, std::numeric_limits<float>::max()};
                }
            } else if (cos_theta > 0.0f) {
                if (std::isfinite(clip_bounds->near_clip)) {
                    min_ray_dist = std::max(0.0f, (clip_bounds->near_clip - origin_depth) / cos_theta);
                }
                if (std::isfinite(clip_bounds->far_clip)) {
                    max_ray_dist = (clip_bounds->far_clip - origin_depth) / cos_theta;
                }
            } else {
                if (std::isfinite(clip_bounds->far_clip)) {
                    min_ray_dist = std::max(0.0f, (clip_bounds->far_clip - origin_depth) / cos_theta);
                }
                if (std::isfinite(clip_bounds->near_clip)) {
                    max_ray_dist = (clip_bounds->near_clip - origin_depth) / cos_theta;
                }
            }
            if (max_ray_dist < min_ray_dist) {
                return {{}, std::numeric_limits<float>::max()};
            }
        }

        float closest_world_dist = max_ray_dist;
        bool found_hit = false;
        std::string closest_name;

        for (const auto* node : scene_.getNodes()) {
            if (!node)
                continue;
            if (scope && !scope->allows(node->id))
                continue;
            if (mesh_only && (node->type != core::NodeType::MESH || !node->mesh))
                continue;
            if (node->type != core::NodeType::SPLAT && node->type != core::NodeType::MESH && node->type != core::NodeType::POINTCLOUD)
                continue;
            if (!scene_.isNodeEffectivelyVisible(node->id))
                continue;

            glm::mat4 local_to_world = scene_coords::nodeVisualizerWorldTransform(scene_, node->id);
            if (scope) {
                local_to_world = scope->applyTransformOverride(node->id, local_to_world);
            }
            const glm::mat4 world_to_local = glm::inverse(local_to_world);
            const glm::vec3 local_origin = glm::vec3(world_to_local * glm::vec4(ray_origin, 1.0f));
            // Because ray_dir_unit is unit-length, local ray parameter t equals world distance.
            const glm::vec3 local_dir = glm::vec3(world_to_local * glm::vec4(ray_dir_unit, 0.0f));

            const auto effective_mesh = node->evaluated_mesh ? node->evaluated_mesh : node->mesh;
            if (node->type == core::NodeType::MESH && effective_mesh) {
                auto accessor = CpuMeshAccessor::from(node->id, effective_mesh, allow_uncached_download);
                if (!accessor)
                    continue;

                glm::vec3 aabb_min, aabb_max;
                accessor->getBounds(aabb_min, aabb_max);

                float aabb_t = 0.0f;
                if (!rayAABBEntry(local_origin, local_dir, aabb_min, aabb_max, min_ray_dist, closest_world_dist, aabb_t))
                    continue;

                const float t_hit = accessor->rayIntersect(local_origin, local_dir, min_ray_dist, closest_world_dist);
                if (t_hit > 0.0f && (!found_hit || t_hit < closest_world_dist)) {
                    closest_world_dist = t_hit;
                    closest_name = node->name;
                    found_hit = true;
                }
            } else {
                glm::vec3 local_min, local_max;
                if (!scene_.getNodeBounds(node->id, local_min, local_max))
                    continue;

                float t_hit = 0.0f;
                if (!rayAABBEntry(local_origin, local_dir, local_min, local_max, min_ray_dist, closest_world_dist, t_hit))
                    continue;

                if (!found_hit || t_hit < closest_world_dist) {
                    closest_world_dist = t_hit;
                    closest_name = node->name;
                    found_hit = true;
                }
            }
        }
        return {std::move(closest_name), found_hit ? closest_world_dist : std::numeric_limits<float>::max()};
    }

    std::vector<std::string> SceneManager::pickNodesInScreenRect(
        const glm::vec2& rect_min, const glm::vec2& rect_max,
        const glm::mat4& view, const glm::mat4& proj,
        const glm::ivec2& viewport_size) const {

        constexpr float BEHIND_CAMERA = -1e10f;
        constexpr int BBOX_CORNERS = 8;

        std::vector<std::string> result;

        const auto projectToScreen = [&](const glm::vec3& world_pos) -> glm::vec2 {
            const glm::vec4 clip = proj * view * glm::vec4(world_pos, 1.0f);
            if (clip.w <= 0.0f)
                return glm::vec2(BEHIND_CAMERA);
            const glm::vec3 ndc = glm::vec3(clip) / clip.w;
            return glm::vec2(
                (ndc.x * 0.5f + 0.5f) * static_cast<float>(viewport_size.x),
                (1.0f - (ndc.y * 0.5f + 0.5f)) * static_cast<float>(viewport_size.y));
        };

        const auto rectsOverlap = [](const glm::vec2& a_min, const glm::vec2& a_max,
                                     const glm::vec2& b_min, const glm::vec2& b_max) {
            return !(a_max.x < b_min.x || b_max.x < a_min.x ||
                     a_max.y < b_min.y || b_max.y < a_min.y);
        };

        const float camera_frustum_scale = [&]() {
            if (const auto* const rendering_manager = services().renderingOrNull()) {
                const auto settings = rendering_manager->getSettings();
                if (settings.show_camera_frustums)
                    return std::max(settings.camera_frustum_scale, 0.0f);
            }
            return 0.0f;
        }();

        for (const auto* node : scene_.getNodes()) {
            if (node->type != core::NodeType::SPLAT && node->type != core::NodeType::MESH && node->type != core::NodeType::POINTCLOUD)
                continue;
            if (!scene_.isNodeEffectivelyVisible(node->id))
                continue;

            const glm::mat4 world_transform = scene_coords::nodeVisualizerWorldTransform(scene_, node->id);

            const auto effective_mesh = node->evaluated_mesh ? node->evaluated_mesh : node->mesh;
            if (node->type == core::NodeType::MESH && effective_mesh) {
                auto accessor = CpuMeshAccessor::from(node->id, effective_mesh);
                if (!accessor)
                    continue;

                glm::vec3 aabb_min, aabb_max;
                accessor->getBounds(aabb_min, aabb_max);

                glm::vec2 screen_aabb_min(1e10f);
                glm::vec2 screen_aabb_max(-1e10f);
                bool aabb_visible = false;
                for (int i = 0; i < BBOX_CORNERS; ++i) {
                    const glm::vec3 corner(
                        (i & 1) ? aabb_max.x : aabb_min.x,
                        (i & 2) ? aabb_max.y : aabb_min.y,
                        (i & 4) ? aabb_max.z : aabb_min.z);
                    const glm::vec2 sp = projectToScreen(
                        glm::vec3(world_transform * glm::vec4(corner, 1.0f)));
                    if (sp.x > BEHIND_CAMERA + 1e5f) {
                        screen_aabb_min = glm::min(screen_aabb_min, sp);
                        screen_aabb_max = glm::max(screen_aabb_max, sp);
                        aabb_visible = true;
                    }
                }
                if (!aabb_visible || !rectsOverlap(rect_min, rect_max, screen_aabb_min, screen_aabb_max))
                    continue;

                const int64_t nv = accessor->verts_cpu.size(0);
                bool hit = false;
                for (int64_t vi = 0; vi < nv; ++vi) {
                    const glm::vec2 sp = projectToScreen(
                        glm::vec3(world_transform * glm::vec4(accessor->vertex(vi), 1.0f)));
                    if (sp.x > BEHIND_CAMERA + 1e5f &&
                        sp.x >= rect_min.x && sp.x <= rect_max.x &&
                        sp.y >= rect_min.y && sp.y <= rect_max.y) {
                        hit = true;
                        break;
                    }
                }
                if (hit)
                    result.push_back(node->name);
            } else {
                glm::vec3 local_min, local_max;
                if (!scene_.getNodeBounds(node->id, local_min, local_max))
                    continue;

                glm::vec2 screen_min(1e10f);
                glm::vec2 screen_max(-1e10f);
                bool any_visible = false;

                for (int i = 0; i < BBOX_CORNERS; ++i) {
                    const glm::vec3 corner(
                        (i & 1) ? local_max.x : local_min.x,
                        (i & 2) ? local_max.y : local_min.y,
                        (i & 4) ? local_max.z : local_min.z);
                    const glm::vec3 world_corner = glm::vec3(world_transform * glm::vec4(corner, 1.0f));
                    const glm::vec2 screen_pos = projectToScreen(world_corner);

                    if (screen_pos.x > BEHIND_CAMERA + 1e5f) {
                        screen_min = glm::min(screen_min, screen_pos);
                        screen_max = glm::max(screen_max, screen_pos);
                        any_visible = true;
                    }
                }

                if (any_visible && rectsOverlap(rect_min, rect_max, screen_min, screen_max))
                    result.push_back(node->name);
            }
        }

        for (const auto* node : scene_.getNodes()) {
            if (node->type != core::NodeType::CAMERA || !node->camera)
                continue;
            if (!scene_.isNodeEffectivelyVisible(node->id))
                continue;

            auto R_tensor = node->camera->R();
            auto T_tensor = node->camera->T();
            if (!R_tensor.is_valid() || !T_tensor.is_valid())
                continue;

            if (R_tensor.device() != lfs::core::Device::CPU)
                R_tensor = R_tensor.cpu();
            if (T_tensor.device() != lfs::core::Device::CPU)
                T_tensor = T_tensor.cpu();

            glm::mat4 w2c(1.0f);
            auto R_acc = R_tensor.accessor<float, 2>();
            auto T_acc = T_tensor.accessor<float, 1>();
            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j)
                    w2c[j][i] = R_acc(i, j);
                w2c[3][i] = T_acc(i);
            }
            glm::mat4 cam_scene_transform(1.0f);
            if (const auto transform = scene_.getCameraSceneTransformByUid(node->camera->uid())) {
                cam_scene_transform = rendering::dataWorldTransformToVisualizerWorld(*transform);
            }

            const glm::mat4 visualizer_c2w =
                cam_scene_transform * glm::inverse(w2c) * rendering::DATA_TO_VISUALIZER_CAMERA_AXES_4;
            const glm::vec3 cam_pos = glm::vec3(visualizer_c2w[3]);

            const bool is_equirect =
                node->camera->camera_model_type() == core::CameraModelType::EQUIRECTANGULAR;
            const bool is_ortho =
                node->camera->camera_model_type() == core::CameraModelType::ORTHO;
            if (camera_frustum_scale > 0.0f &&
                node->camera->camera_width() > 0 &&
                node->camera->camera_height() > 0 &&
                (is_equirect || is_ortho || node->camera->FoVy() > 0.0f)) {
                // Match selection bounds to the calibrated (or rectified)
                // lens shape independently of the training image resolution.
                const auto lens_spec = core::computeCameraLensSpec(*node->camera);
                const glm::mat4 frustum_model =
                    core::cameraLensModelMatrix(lens_spec, visualizer_c2w, camera_frustum_scale);

                glm::vec2 screen_min(1e10f);
                glm::vec2 screen_max(-1e10f);
                bool any_visible = false;

                for (const auto& local_point : core::cameraLensBoundPointsLocal(lens_spec)) {
                    const glm::vec2 screen_pos = projectToScreen(
                        glm::vec3(frustum_model * glm::vec4(local_point, 1.0f)));
                    if (screen_pos.x > BEHIND_CAMERA + 1e5f) {
                        screen_min = glm::min(screen_min, screen_pos);
                        screen_max = glm::max(screen_max, screen_pos);
                        any_visible = true;
                    }
                }

                if (any_visible && rectsOverlap(rect_min, rect_max, screen_min, screen_max)) {
                    result.push_back(node->name);
                    continue;
                }
            }

            const glm::vec2 screen_pos = projectToScreen(cam_pos);
            if (screen_pos.x <= BEHIND_CAMERA + 1e5f)
                continue;

            if (screen_pos.x >= rect_min.x && screen_pos.x <= rect_max.x &&
                screen_pos.y >= rect_min.y && screen_pos.y <= rect_max.y) {
                result.push_back(node->name);
            }
        }

        return result;
    }

    // ========== Node Transforms ==========

    bool SceneManager::setNodeTransform(const std::string& name, const glm::mat4& transform) {
        const auto* node = scene_.getNode(name);
        if (!node)
            return false;
        if (scene_.isNodeEffectivelyLocked(node->id)) {
            LOG_WARN("Cannot transform '{}': node is locked", name);
            return false;
        }
        scene_.setNodeTransform(name, transform);
        return true;
    }

    glm::mat4 SceneManager::getNodeTransform(const std::string& name) const {
        return scene_.getNodeTransform(name);
    }

    void SceneManager::setSelectedNodeTransform(const glm::mat4& transform) {
        std::string node_name;
        {
            std::shared_lock slock(selection_.mutex());
            const auto& ids = selection_.selectedNodeIds();
            if (ids.empty()) {
                LOG_TRACE("No node selected for transform");
                return;
            }
            const auto* node = scene_.getNodeById(*ids.begin());
            if (!node)
                return;
            node_name = node->name;
        }

        LOG_DEBUG("setSelectedNodeTransform '{}': pos=[{:.2f}, {:.2f}, {:.2f}]",
                  node_name, transform[3][0], transform[3][1], transform[3][2]);
        setNodeTransform(node_name, transform);
    }

    glm::mat4 SceneManager::getSelectedNodeTransform() const {
        std::string node_name;
        {
            std::shared_lock slock(selection_.mutex());
            const auto& ids = selection_.selectedNodeIds();
            if (ids.empty())
                return glm::mat4(1.0f);
            const auto* node = scene_.getNodeById(*ids.begin());
            if (!node)
                return glm::mat4(1.0f);
            node_name = node->name;
        }

        return scene_.getNodeTransform(node_name);
    }

    glm::vec3 SceneManager::getSelectionCenter() const {
        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return glm::vec3(0.0f);

        if (ids.size() == 1) {
            const auto* node = scene_.getNodeById(*ids.begin());
            if (!node)
                return glm::vec3(0.0f);
            return scene_.getNodeBoundsCenter(node->id);
        }

        glm::vec3 total_min(std::numeric_limits<float>::max());
        glm::vec3 total_max(std::numeric_limits<float>::lowest());
        bool has_bounds = false;

        for (const core::NodeId id : ids) {
            const auto* node = scene_.getNodeById(id);
            if (!node)
                continue;

            glm::vec3 node_min, node_max;
            if (scene_.getNodeBounds(node->id, node_min, node_max)) {
                total_min = glm::min(total_min, node_min);
                total_max = glm::max(total_max, node_max);
                has_bounds = true;
            }
        }

        return has_bounds ? (total_min + total_max) * 0.5f : glm::vec3(0.0f);
    }

    glm::vec3 SceneManager::getSelectionWorldCenter() const {
        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return glm::vec3(0.0f);

        glm::vec3 total_min(std::numeric_limits<float>::max());
        glm::vec3 total_max(std::numeric_limits<float>::lowest());
        bool has_bounds = false;

        for (const core::NodeId id : ids) {
            const auto* node = scene_.getNodeById(id);
            if (!node)
                continue;

            glm::vec3 local_min, local_max;
            if (!scene_.getNodeBounds(node->id, local_min, local_max))
                continue;

            const glm::mat4 world_transform = scene_coords::nodeDataWorldTransform(scene_, node->id);
            const glm::vec3 corners[8] = {
                {local_min.x, local_min.y, local_min.z},
                {local_max.x, local_min.y, local_min.z},
                {local_min.x, local_max.y, local_min.z},
                {local_max.x, local_max.y, local_min.z},
                {local_min.x, local_min.y, local_max.z},
                {local_max.x, local_min.y, local_max.z},
                {local_min.x, local_max.y, local_max.z},
                {local_max.x, local_max.y, local_max.z}};

            for (const auto& corner : corners) {
                const glm::vec3 world_corner = glm::vec3(world_transform * glm::vec4(corner, 1.0f));
                total_min = glm::min(total_min, world_corner);
                total_max = glm::max(total_max, world_corner);
            }
            has_bounds = true;
        }

        return has_bounds ? (total_min + total_max) * 0.5f : glm::vec3(0.0f);
    }

    glm::vec3 SceneManager::getSelectionVisualizerWorldCenter() const {
        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return glm::vec3(0.0f);

        glm::vec3 total_min(std::numeric_limits<float>::max());
        glm::vec3 total_max(std::numeric_limits<float>::lowest());
        bool has_bounds = false;

        for (const core::NodeId id : ids) {
            const auto* node = scene_.getNodeById(id);
            if (!node)
                continue;

            glm::vec3 local_min, local_max;
            if (!scene_.getNodeBounds(node->id, local_min, local_max))
                continue;

            const glm::mat4 world_transform = scene_coords::nodeVisualizerWorldTransform(scene_, node->id);
            const glm::vec3 corners[8] = {
                {local_min.x, local_min.y, local_min.z},
                {local_max.x, local_min.y, local_min.z},
                {local_min.x, local_max.y, local_min.z},
                {local_max.x, local_max.y, local_min.z},
                {local_min.x, local_min.y, local_max.z},
                {local_max.x, local_min.y, local_max.z},
                {local_min.x, local_max.y, local_max.z},
                {local_max.x, local_max.y, local_max.z}};

            for (const auto& corner : corners) {
                const glm::vec3 world_corner = glm::vec3(world_transform * glm::vec4(corner, 1.0f));
                total_min = glm::min(total_min, world_corner);
                total_max = glm::max(total_max, world_corner);
            }
            has_bounds = true;
        }

        return has_bounds ? (total_min + total_max) * 0.5f : glm::vec3(0.0f);
    }

    // ========== Cropbox Operations ==========

    core::NodeId SceneManager::getSelectedNodeCropBoxId() const {
        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return core::NULL_NODE;

        const auto* node = scene_.getNodeById(*ids.begin());
        if (!node)
            return core::NULL_NODE;

        // If selected node is a cropbox, return its ID
        if (node->type == core::NodeType::CROPBOX) {
            return node->id;
        }

        // A point cloud's secondary Crop is selected directly, never through its owner.
        for (const core::NodeId child_id : node->children) {
            const auto* const child = scene_.getNodeById(child_id);
            if (child && child->type == core::NodeType::CROPBOX && child->cropRole() == core::CropRole::Primary) {
                return child_id;
            }
        }

        // If selected node is a splat or pointcloud, return its cropbox child
        if (node->type == core::NodeType::SPLAT || node->type == core::NodeType::POINTCLOUD) {
            return scene_.getCropBoxForSplat(node->id);
        }

        // For groups, no cropbox
        return core::NULL_NODE;
    }

    core::NodeId SceneManager::getActiveSelectionCropBoxId() const {
        const auto renderable_cropboxes = scene_.getRenderableCropBoxes();

        const core::NodeId selected_cropbox_id = getSelectedNodeCropBoxId();
        if (selected_cropbox_id != core::NULL_NODE &&
            containsEnabledScopedRenderableNode(renderable_cropboxes, selected_cropbox_id)) {
            return selected_cropbox_id;
        }

        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (!ids.empty()) {
            return core::NULL_NODE;
        }

        core::NodeId single_id = core::NULL_NODE;
        for (const auto& cropbox : renderable_cropboxes) {
            if (!cropbox.data || !cropbox.data->enabled || cropbox.parent_node_index < 0) {
                continue;
            }
            if (single_id != core::NULL_NODE) {
                return core::NULL_NODE;
            }
            single_id = cropbox.node_id;
        }

        return single_id;
    }

    void SceneManager::syncCropBoxToRenderSettings() {
        // Scene graph is single source of truth - just trigger re-render
        if (services().renderingOrNull()) {
            services().renderingOrNull()->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
        }
    }

    // ========== Ellipsoid Operations ==========

    core::NodeId SceneManager::getSelectedNodeEllipsoidId() const {
        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return core::NULL_NODE;

        const auto* node = scene_.getNodeById(*ids.begin());
        if (!node)
            return core::NULL_NODE;

        if (node->type == core::NodeType::ELLIPSOID) {
            return node->id;
        }

        // A point cloud's secondary Crop is selected directly, never through its owner.
        for (const core::NodeId child_id : node->children) {
            const auto* const child = scene_.getNodeById(child_id);
            if (child && child->type == core::NodeType::ELLIPSOID && child->cropRole() == core::CropRole::Primary) {
                return child_id;
            }
        }

        if (node->type == core::NodeType::SPLAT || node->type == core::NodeType::POINTCLOUD) {
            return scene_.getEllipsoidForSplat(node->id);
        }

        return core::NULL_NODE;
    }

    core::NodeId SceneManager::getActiveSelectionEllipsoidId() const {
        const auto renderable_ellipsoids = scene_.getRenderableEllipsoids();

        const core::NodeId selected_ellipsoid_id = getSelectedNodeEllipsoidId();
        if (selected_ellipsoid_id != core::NULL_NODE &&
            containsEnabledScopedRenderableNode(renderable_ellipsoids, selected_ellipsoid_id)) {
            return selected_ellipsoid_id;
        }

        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (!ids.empty()) {
            return core::NULL_NODE;
        }

        core::NodeId single_id = core::NULL_NODE;
        for (const auto& ellipsoid : renderable_ellipsoids) {
            if (!ellipsoid.data || !ellipsoid.data->enabled || ellipsoid.parent_node_index < 0) {
                continue;
            }
            if (single_id != core::NULL_NODE) {
                return core::NULL_NODE;
            }
            single_id = ellipsoid.node_id;
        }

        return single_id;
    }

    core::NodeId SceneManager::getSelectedNodeCropPolygonId() const {
        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (ids.empty())
            return core::NULL_NODE;

        const auto* node = scene_.getNodeById(*ids.begin());
        if (!node)
            return core::NULL_NODE;
        if (node->type == core::NodeType::CROP_POLYGON)
            return node->id;
        return node->type == core::NodeType::SPLAT || node->type == core::NodeType::POINTCLOUD
                   ? scene_.getCropPolygonForSplat(node->id)
                   : core::NULL_NODE;
    }

    core::NodeId SceneManager::getActiveSelectionCropPolygonId() const {
        const auto renderable_polygons = scene_.getRenderableCropPolygons();

        const core::NodeId selected_polygon_id = getSelectedNodeCropPolygonId();
        if (selected_polygon_id != core::NULL_NODE &&
            containsEnabledScopedRenderableNode(renderable_polygons, selected_polygon_id)) {
            return selected_polygon_id;
        }

        std::shared_lock slock(selection_.mutex());
        const auto& ids = selection_.selectedNodeIds();
        if (!ids.empty()) {
            return core::NULL_NODE;
        }

        core::NodeId single_id = core::NULL_NODE;
        for (const auto& polygon : renderable_polygons) {
            if (!polygon.data || !polygon.data->enabled || polygon.parent_node_index < 0) {
                continue;
            }
            if (single_id != core::NULL_NODE) {
                return core::NULL_NODE;
            }
            single_id = polygon.node_id;
        }

        return single_id;
    }

    void SceneManager::syncDatasetCameraFrustumsToRenderSettings() {
        auto* rm = services().renderingOrNull();
        if (!rm || scene_.getAllCameras().empty())
            return;

        auto settings = rm->getSettings();
        if (settings.show_camera_frustums)
            return;

        settings.show_camera_frustums = true;
        rm->updateSettings(settings);
    }

    void SceneManager::finalizeDatasetSceneLoad(
        const std::filesystem::path& dataset_path,
        const std::filesystem::path& scene_path,
        const lfs::core::events::state::SceneLoaded::Type type,
        const size_t num_gaussians,
        const int checkpoint_iteration,
        const bool colmap_from_scene) {
        auto source = colmapExportSource(dataset_path, colmap_from_scene);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            content_type_ = ContentType::Dataset;
            dataset_path_ = dataset_path;
            colmap_export_source_ = std::move(source);
        }

        state::SceneLoaded{
            .scene = nullptr,
            .path = scene_path,
            .type = type,
            .num_gaussians = num_gaussians,
            .checkpoint_iteration = checkpoint_iteration}
            .emit();

        python::set_application_scene(&scene_);
        syncDatasetCameraFrustumsToRenderSettings();
    }

    std::optional<SceneManager::ColmapExportSource> SceneManager::getColmapExportSource() const {
        std::lock_guard lock(state_mutex_);
        if (content_type_ != ContentType::Dataset || dataset_path_.empty())
            return std::nullopt;
        if (in_memory_dataset_backup_ && in_memory_dataset_backup_->loader_used == kSlamInMemoryLoader &&
            in_memory_dataset_backup_->staging_root == dataset_path_) {
            return ColmapExportSource{
                .folder = dataset_path_,
                .from_scene = true,
                .original_points = in_memory_dataset_backup_->point_cloud};
        }
        return colmap_export_source_;
    }

    SceneManager::ColmapExportSnapshot SceneManager::captureColmapExportSnapshot(
        std::shared_ptr<const core::PointCloud> original_points) const {
        const auto& scene = getScene();
        const auto cameras = scene.getAllCameras();
        ColmapExportSnapshot snapshot;
        snapshot.cameras.reserve(cameras.size());
        for (const auto& camera : cameras) {
            if (!camera)
                continue;
            snapshot.cameras.push_back(io::ColmapCameraWriteData{
                .camera = camera,
                .data_world_transform = scene.getCameraSceneTransformByUid(camera->uid()).value_or(glm::mat4(1.0f)),
            });
        }

        if (const auto* node = scene.getDatasetPointCloudNode()) {
            if (scene.isNodeEffectivelyVisible(node->id)) {
                snapshot.point_cloud = node->point_cloud;
                snapshot.point_cloud_transform = scene.getWorldTransform(node->id);
            }
        }
        if (!snapshot.point_cloud) {
            snapshot.point_cloud = std::move(original_points);
            // Use the dataset transform for the original SLAM or on-disk cloud.
            for (const auto* node : scene.getNodes()) {
                if (node && node->type == core::NodeType::DATASET) {
                    snapshot.point_cloud_transform = scene.getWorldTransform(node->id);
                    break;
                }
            }
        }

        return snapshot;
    }

    // Cameras and point clouds can be viewed without a trainer; the training
    // backend only controls whether training can be prepared. An empty result
    // means the dataset opens for viewing.
    static lfs::Result<std::shared_ptr<lfs::training::Trainer>> createDatasetTrainer(
        [[maybe_unused]] core::Scene& scene,
        [[maybe_unused]] const lfs::core::param::TrainingParameters& params) {
#if LFS_BUILD_TRAINER
        const auto backend = lfs::core::default_gpu_backend();
        if (!lfs::core::gpu_backend_available(backend)) {
            LOG_INFO("Dataset ready for viewing; the training GPU backend is unavailable");
            return nullptr;
        }
        if (const auto unavailable = lfs::training::unavailable_training_reason(
                params, backend, lfs::training::training_loader_dependencies(params))) {
            LOG_INFO("{}", *unavailable);
            return nullptr;
        }
        auto trainer = std::make_shared<lfs::training::Trainer>(scene);
        if (auto updated = trainer->setParams(params); !updated)
            return std::move(updated.error());
        return trainer;
#else
        return nullptr;
#endif
    }

    std::expected<void, std::string> SceneManager::applyLoadedDataset(
        const std::filesystem::path& path,
        lfs::core::param::TrainingParameters& params,
        lfs::io::LoadResult&& load_result,
        bool* const storage_adopted, const core::CameraSplitByIdentity* split, PreparedTrainingReset* reset) {
        LOG_TIMER("SceneManager::applyLoadedDataset");

        try {
            auto cloneCpuTensor = [](const lfs::core::Tensor& t) -> lfs::core::Tensor {
                return t.is_valid() ? t.cpu().contiguous().clone() : lfs::core::Tensor{};
            };

            std::optional<InMemoryDatasetBackup> captured_backup;
            const bool is_slam_handoff = load_result.loader_used == kSlamInMemoryLoader;
            const bool retain_in_memory_backup =
                !params.temporal_training &&
                std::holds_alternative<lfs::io::LoadedScene>(load_result.data) &&
                (is_slam_handoff ||
                 (!path.empty() && !lfs::io::Loader::isDatasetPath(path)));
            if (retain_in_memory_backup) {
                const auto& loaded_scene = std::get<lfs::io::LoadedScene>(load_result.data);
                InMemoryDatasetBackup backup;
                backup.staging_root = path;
                backup.scene_center = cloneCpuTensor(load_result.scene_center);
                backup.georeference = load_result.georeference;
                backup.images_have_alpha = load_result.images_have_alpha;
                backup.loader_used = load_result.loader_used;
                backup.cameras.reserve(loaded_scene.cameras.size());
                for (const auto& cam : loaded_scene.cameras) {
                    if (!cam)
                        continue;
                    InMemoryCameraSnapshot snap;
                    snap.R = cloneCpuTensor(cam->R());
                    snap.T = cloneCpuTensor(cam->T());
                    snap.focal_x = cam->focal_x();
                    snap.focal_y = cam->focal_y();
                    snap.center_x = cam->center_x();
                    snap.center_y = cam->center_y();
                    snap.radial_distortion = cloneCpuTensor(cam->radial_distortion());
                    snap.tangential_distortion = cloneCpuTensor(cam->tangential_distortion());
                    snap.camera_model_type = cam->camera_model_type();
                    snap.image_name = cam->image_name();
                    snap.image_path = cam->image_path();
                    snap.mask_path = cam->mask_path();
                    snap.extra_mask_paths = cam->extra_mask_paths();
                    snap.camera_width = cam->camera_width();
                    snap.camera_height = cam->camera_height();
                    snap.uid = cam->uid();
                    snap.camera_id = cam->camera_id();
                    snap.depth_path = cam->depth_path();
                    snap.normal_path = cam->normal_path();
                    snap.has_alpha = cam->has_alpha();
                    snap.has_image = cam->has_image();
                    snap.capture_seconds = cam->capture_seconds();
                    snap.undistort_precomputed = cam->is_undistort_precomputed();
                    snap.undistort_prepared = cam->is_undistort_prepared();
                    if (snap.undistort_precomputed)
                        snap.undistort_params = cam->undistort_params();
                    backup.cameras.push_back(std::move(snap));
                }
                if (loaded_scene.point_cloud) {
                    auto pc_copy = std::make_shared<lfs::core::PointCloud>();
                    pc_copy->means = cloneCpuTensor(loaded_scene.point_cloud->means);
                    pc_copy->colors = cloneCpuTensor(loaded_scene.point_cloud->colors);
                    pc_copy->normals = cloneCpuTensor(loaded_scene.point_cloud->normals);
                    pc_copy->emit_zero_normals = loaded_scene.point_cloud->emit_zero_normals;
                    pc_copy->attribute_names = loaded_scene.point_cloud->attribute_names;
                    backup.point_cloud = std::move(pc_copy);
                }
                captured_backup = std::move(backup);
            }

            auto dataset_params = params;
            dataset_params.dataset.data_path = path;
            dataset_params.dataset.colmap_from_scene = retain_in_memory_backup && is_slam_handoff;

            PreparedDataset stage;
            std::optional<TrainerManager::AutoScheduleSuspension> publication;
            if (auto* manager = services().trainerOrNull(); manager && !reset)
                publication.emplace(manager->suspendAutoScheduleReconciliation(true));
            stage.scene = core::Scene::createRestoreStage(scene_);
            if (auto applied = lfs::training::applyLoadResultToScene(dataset_params, *stage.scene, std::move(load_result), split);
                !applied)
                return std::unexpected(std::move(applied.error()));
            stage.scene->installRestoreSelectionState({});
            if (reset) {
                if (auto result = reset->prepare_scene(*stage.scene); !result)
                    return std::unexpected(std::string(result.error().user_message()));
            }
            const bool trainable = stage.scene->hasTrainingData(dataset_params.temporal_training);
            if (!trainable && reset)
                return std::unexpected("Reset dataset has no training data");
            if (trainable && dataset_params.temporal_training)
                dataset_params.apply_temporal_defaults();
            const bool default_mask = prepareDatasetMaskDefault(*stage.scene, dataset_params, services().paramsOrNull());
            bool default_mask_from_camera_masks = false;
            if (default_mask && !dataset_params.dataset.camera_masks.empty()) {
                const auto image_masks = findImageMasks(*stage.scene);
                default_mask_from_camera_masks =
                    !image_masks.file &&
                    !(image_masks.alpha && dataset_params.optimization.use_alpha_as_mask);
            }
            if (const auto error = dataset_params.validate(); !error.empty())
                return std::unexpected(error);
            if (trainable) {
                auto trainer = createDatasetTrainer(*stage.scene, dataset_params);
                if (!trainer)
                    return std::unexpected(lfs::format_for_developer(trainer.error()));
                if (!*trainer && reset)
                    return std::unexpected("Reset dataset cannot be trained on the current GPU backend");
                if (*trainer) {
                    stage.trainer.emplace(std::move(*trainer));
                    stage.trainer->default_mask = default_mask;
                    stage.trainer->default_mask_from_camera_masks = default_mask_from_camera_masks;
                    stage.trainer->reset = reset;
                }
            }
            stage.root = dataset_params.temporal_training ? path.parent_path() : path;
            stage.source = colmapExportSource(stage.root, dataset_params.dataset.colmap_from_scene);
            stage.backup = std::move(captured_backup);
            stage.params = dataset_params;
            const state::SceneLoaded loaded{.scene = nullptr, .path = path, .type = state::SceneLoaded::Type::Dataset, .num_gaussians = stage.scene->getTrainingModelGaussianCount(), .checkpoint_iteration = 0};
            const bool installs_trainer = stage.trainer.has_value();
            if (!replaceScene(false, false, &stage))
                return std::unexpected("Dataset replacement refused while the scene or trainer is busy");
            if (storage_adopted)
                *storage_adopted = true;
            // Installing a trainer sets the default; a dataset without one still has to keep it.
            if (auto* const manager = services().paramsOrNull(); manager && default_mask && !installs_trainer)
                static_cast<void>(manager->applyDatasetMaskDefault(true, /*preview=*/false, default_mask_from_camera_masks));
            params.optimization.mask_mode = dataset_params.optimization.mask_mode;
            publication.reset();
            try {
                core::Scene::Transaction txn(scene_);
                scene_.notifyMutation(core::Scene::MutationType::NODE_ADDED);
                scene_.notifyMutation(core::Scene::MutationType::CAMERA_TRAINING_CHANGED);
                loaded.emit();
                syncDatasetCameraFrustumsToRenderSettings();
                showDatasetPointCloud();
            } catch (const std::exception& error) {
                LOG_ERROR("Dataset committed but display notification failed: {}", error.what());
            }
            return {};
        } catch (const std::exception& e) {
            LOG_ERROR("applyLoadedDataset failed: {}", e.what());
            return std::unexpected(e.what());
        }
    }

    std::expected<void, std::string> SceneManager::loadDataset(const std::filesystem::path& path,
                                                               lfs::core::param::TrainingParameters& params,
                                                               const core::CameraSplitByIdentity* const split, PreparedTrainingReset* reset) {
        LOG_TIMER("SceneManager::loadDataset");

        // Emit start event for progress tracking
        state::DatasetLoadStarted{.path = path}.emit();

        try {
            LOG_INFO("Loading dataset: {}", lfs::core::path_to_utf8(path));

            // Setup training parameters
            auto dataset_params = params;
            dataset_params.dataset.data_path = path;
            dataset_params.dataset.colmap_from_scene = false;

            const auto install = [&](io::LoadResult&& data) {
                auto result = applyLoadedDataset(path, dataset_params, std::move(data), nullptr, split, reset);
                if (result) {
                    params.optimization.mask_mode = dataset_params.optimization.mask_mode;
                    params.dataset.camera_masks = dataset_params.dataset.camera_masks;
                }
                try {
                    const auto gaussians = result ? scene_.getTrainingModelGaussianCount() : 0;
                    state::DatasetLoadCompleted{
                        .path = path,
                        .success = result.has_value(),
                        .error = result ? std::nullopt : std::optional(result.error()),
                        .num_images = result ? scene_.getAllCameras().size() : 0,
                        .num_points = result && !gaussians ? visiblePointCloudPointCount(scene_) : gaussians}
                        .emit();
                } catch (const std::exception& error) {
                    LOG_ERROR("Dataset completion notification failed: {}", error.what());
                }
                return result;
            };
            const bool explicit_colmap_capture = !dataset_params.temporal_training &&
                                                 lfs::training::is_synchronized_colmap_capture_manifest(path);
            dataset_params.temporal_training |= explicit_colmap_capture;
            if (dataset_params.temporal_training) {
#if LFS_BUILD_TRAINER
                auto loaded = lfs::training::loadTemporalDatasetPreview(dataset_params);
                if (!loaded) {
                    const auto error = loaded.error().format();
                    state::DatasetLoadCompleted{.path = path, .success = false, .error = error, .num_images = 0, .num_points = 0}.emit();
                    return std::unexpected(error);
                }
                auto* const gui = services().guiOrNull();
                auto* const viewer = gui ? gui->getViewer() : nullptr;
                // The synchronous caller must validate the capture before replacing the project.
                if (explicit_colmap_capture && !reset && viewer && !viewer->resetUntitledSessionForReplaceLoad()) {
                    std::string error = "Failed to reset the project for dataset replacement.";
                    state::DatasetLoadCompleted{.path = path, .success = false, .error = error, .num_images = 0, .num_points = 0}.emit();
                    return std::unexpected(std::move(error));
                }
                return install(std::move(*loaded));
#else
                std::string error = "Synchronized captures need a build with training";
                state::DatasetLoadCompleted{.path = path, .success = false, .error = error, .num_images = 0, .num_points = 0}.emit();
                return std::unexpected(std::move(error));
#endif
            }

            if (!dataset_params.temporal_training) {
                std::optional<InMemoryDatasetBackup> backup_to_replay;
                {
                    std::lock_guard<std::mutex> lock(state_mutex_);
                    if (in_memory_dataset_backup_ &&
                        path.lexically_normal() == in_memory_dataset_backup_->staging_root.lexically_normal()) {
                        backup_to_replay = in_memory_dataset_backup_;
                    }
                }
                if (backup_to_replay) {
                    LOG_INFO("Reloading in-memory dataset '{}' from retained handoff snapshot ({} cameras)",
                             lfs::core::path_to_utf8(path), backup_to_replay->cameras.size());
                    auto cloneCpuTensor = [](const lfs::core::Tensor& t) -> lfs::core::Tensor {
                        return t.is_valid() ? t.cpu().contiguous().clone() : lfs::core::Tensor{};
                    };
                    std::vector<std::shared_ptr<lfs::core::Camera>> cameras;
                    cameras.reserve(backup_to_replay->cameras.size());
                    lfs::io::UndistortionCache undistortions;
                    for (const auto& snap : backup_to_replay->cameras) {
                        const auto& undistort = snap.undistort_params;
                        const bool prepared = snap.undistort_precomputed && snap.undistort_prepared;
                        // A prepared camera reports its undistorted grid; preparing it again starts from the source lens.
                        const bool from_source = prepared && undistort.src_width > 0 && undistort.src_height > 0;
                        auto cam = std::make_shared<lfs::core::Camera>(
                            cloneCpuTensor(snap.R),
                            cloneCpuTensor(snap.T),
                            from_source ? undistort.src_fx : snap.focal_x,
                            from_source ? undistort.src_fy : snap.focal_y,
                            from_source ? undistort.src_cx : snap.center_x,
                            from_source ? undistort.src_cy : snap.center_y,
                            cloneCpuTensor(snap.radial_distortion),
                            cloneCpuTensor(snap.tangential_distortion),
                            snap.camera_model_type,
                            snap.image_name,
                            snap.image_path,
                            snap.mask_path,
                            from_source ? undistort.src_width : snap.camera_width,
                            from_source ? undistort.src_height : snap.camera_height,
                            snap.uid,
                            snap.camera_id,
                            snap.depth_path,
                            snap.normal_path);
                        if (prepared) {
                            cam->adopt_undistortion(undistort, lfs::core::Camera::UndistortDestination::Explicit);
                            cam->prepare_undistortion();
                            cam->restore_image_dimensions(cam->camera_width(), cam->camera_height(), false);
                        } else if (snap.undistort_precomputed) {
                            cam->adopt_undistortion(undistort);
                        } else {
                            undistortions.adopt(*cam);
                        }
                        cam->set_has_alpha(snap.has_alpha);
                        cam->set_has_image(snap.has_image);
                        cam->set_capture_seconds(snap.capture_seconds);
                        cam->set_extra_mask_paths(snap.extra_mask_paths);
                        cameras.push_back(std::move(cam));
                    }
                    if (!dataset_params.dataset.camera_masks.empty()) {
                        const auto norm_root =
                            lfs::io::normalize_absolute_dir_path(lfs::io::resolve_dataset_root(path));
                        const auto norm_images =
                            !dataset_params.dataset.images.empty()
                                ? lfs::io::normalize_absolute_dir_path(
                                      norm_root / lfs::core::utf8_to_path(dataset_params.dataset.images))
                                : std::filesystem::path{};
                        if (auto synced = lfs::io::sync_camera_masks_on_cameras(
                                cameras, dataset_params.dataset.camera_masks, norm_root, norm_images,
                                /*check_dimensions=*/true);
                            !synced) {
                            const auto error = std::format("Failed to apply camera masks: {}", synced.error().message);
                            state::DatasetLoadCompleted{
                                .path = path,
                                .success = false,
                                .error = error,
                                .num_images = 0,
                                .num_points = 0}
                                .emit();
                            return std::unexpected(error);
                        }
                    }
                    std::shared_ptr<lfs::core::PointCloud> pc_copy;
                    if (backup_to_replay->point_cloud) {
                        pc_copy = std::make_shared<lfs::core::PointCloud>();
                        pc_copy->means = cloneCpuTensor(backup_to_replay->point_cloud->means);
                        pc_copy->colors = cloneCpuTensor(backup_to_replay->point_cloud->colors);
                        pc_copy->normals = cloneCpuTensor(backup_to_replay->point_cloud->normals);
                        pc_copy->emit_zero_normals = backup_to_replay->point_cloud->emit_zero_normals;
                        pc_copy->attribute_names = backup_to_replay->point_cloud->attribute_names;
                    }
                    lfs::io::LoadResult rebuilt{
                        .data = lfs::io::LoadedScene{
                            .cameras = std::move(cameras),
                            .point_cloud = std::move(pc_copy),
                        },
                        .scene_center = cloneCpuTensor(backup_to_replay->scene_center),
                        .images_have_alpha = backup_to_replay->images_have_alpha,
                        .loader_used = backup_to_replay->loader_used,
                        .load_time = std::chrono::milliseconds{0},
                        .warnings = {},
                        .georeference = backup_to_replay->georeference,
                    };
                    return install(std::move(rebuilt));
                }
            }

#if LFS_BUILD_TRAINER
            // A reset keeps the masks of the run it repeats.
            if (!reset) {
                if (auto masks = lfs::training::discoverCameraMasks(dataset_params, dataset_params.overrides);
                    !masks.empty())
                    dataset_params.dataset.camera_masks = std::move(masks);
            }
#endif

            // Validate dataset BEFORE clearing scene
            auto validation_result = lfs::training::validateDatasetPath(dataset_params);
            if (!validation_result) {
                LOG_ERROR("Dataset validation failed: {}", validation_result.error());
                state::DatasetLoadCompleted{
                    .path = path,
                    .success = false,
                    .error = validation_result.error(),
                    .num_images = 0,
                    .num_points = 0}
                    .emit();
                return std::unexpected(validation_result.error());
            }

            // Layout validation does not parse all camera and point records.
            // Finish parsing before replacing the current scene and trainer.
            auto prepared = lfs::training::loadTrainingData(dataset_params);
            if (!prepared) {
                const auto error = std::format("Failed to load dataset: {}", prepared.error().format());
                LOG_ERROR("Failed to load training data: {}", error);
                state::DatasetLoadCompleted{
                    .path = path,
                    .success = false,
                    .error = error,
                    .num_images = 0,
                    .num_points = 0}
                    .emit();
                return std::unexpected(error);
            }

            return install(std::move(*prepared));
        } catch (const std::exception& e) {
            LOG_ERROR("Failed to load dataset: {} (path: {})", e.what(), lfs::core::path_to_utf8(path));

            // Emit failure event instead of throwing
            state::DatasetLoadCompleted{
                .path = path,
                .success = false,
                .error = e.what(),
                .num_images = 0,
                .num_points = 0}
                .emit();
            return std::unexpected(e.what());
        }
    }

    void SceneManager::loadColmapCamerasOnly(const std::filesystem::path& sparse_path) {
        LOG_TIMER("SceneManager::loadColmapCamerasOnly");

        try {
            // Camera uids key the viewport caches and selection, so an additive import must not reuse them.
            int first_uid = 0;
            for (const auto& camera : scene_.getAllCameras()) {
                if (!camera)
                    continue;
                if (camera->uid() == std::numeric_limits<int>::max())
                    throw std::overflow_error("No camera uid is left above the scene's highest one");
                first_uid = std::max(first_uid, camera->uid() + 1);
            }
            auto result = lfs::io::read_colmap_cameras_only(sparse_path, 1.0f, first_uid);
            if (!result) {
                LOG_ERROR("Failed to load COLMAP cameras: {}", result.error().format());
                state::FileDropFailed{
                    .files = {lfs::core::path_to_utf8(sparse_path)},
                    .error = result.error().format()}
                    .emit();
                return;
            }

            auto [cameras, scene_center] = std::move(*result);

            if (cameras.empty()) {
                LOG_WARN("No cameras found in COLMAP sparse folder");
                return;
            }

            {
                core::Scene::Transaction txn(scene_);
                const std::string group_name = makeUniqueNodeName(scene_, "Imported Cameras");
                const core::NodeId group_id = scene_.addCameraGroup(group_name, core::NULL_NODE, cameras.size());
                if (group_id == core::NULL_NODE) {
                    LOG_ERROR("Failed to add imported camera group '{}'", group_name);
                    return;
                }
                for (const auto& cam : cameras) {
                    scene_.addCamera(cam->image_name(), group_id, cam);
                }
            }
            selection_.invalidateNodeMask();

            scene_.setSceneCenter(std::move(scene_center));

            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                colmap_sparse_path_ = sparse_path;
            }

            state::SceneLoaded{
                .scene = nullptr,
                .path = sparse_path,
                .type = state::SceneLoaded::Type::Dataset,
                .num_gaussians = 0}
                .emit();

            python::set_application_scene(&scene_);

            LOG_INFO("Imported {} cameras from COLMAP (no images required)", cameras.size());

        } catch (const std::exception& e) {
            LOG_ERROR("Failed to import COLMAP cameras: {}", e.what());
            state::FileDropFailed{
                .files = {lfs::core::path_to_utf8(sparse_path)},
                .error = e.what()}
                .emit();
        }
    }

    void SceneManager::prepareTrainingFromScene() {
#if LFS_BUILD_TRAINER
        if (!scene_.hasTrainingData(false)) {
            LOG_ERROR("Cannot prepare training: scene has no cameras");
            return;
        }

        auto* trainer_mgr = services().trainerOrNull();
        if (!trainer_mgr) {
            LOG_ERROR("Cannot prepare training: no trainer manager");
            return;
        }

        try {
            const auto source = getColmapExportSource();
            auto trainer = std::make_unique<lfs::training::Trainer>(scene_);
            if (source && source->from_scene) {
                auto params = trainer->getParams();
                params.dataset.data_path = source->folder;
                params.dataset.colmap_from_scene = true;
                if (auto updated = trainer->setParams(params); !updated) {
                    LOG_ERROR("Cannot prepare training: {}", lfs::format_for_developer(updated.error()));
                    return;
                }
            }
            trainer_mgr->setScene(&scene_);
            trainer_mgr->setTrainer(std::move(trainer));

            {
                std::lock_guard<std::mutex> lock(state_mutex_);
                content_type_ = ContentType::Dataset;
            }

            const size_t num_points = visiblePointCloudPointCount(scene_);
            const size_t num_cameras = scene_.getAllCameras().size();

            state::SceneLoaded{
                .scene = nullptr,
                .path = {},
                .type = state::SceneLoaded::Type::Dataset,
                .num_gaussians = 0}
                .emit();

            python::set_application_scene(&scene_);

            LOG_INFO("Trainer prepared from scene: {} cameras, {} points", num_cameras, num_points);
        } catch (const std::exception& e) {
            LOG_ERROR("Failed to prepare training from scene: {}", e.what());
        }

#else
        LOG_ERROR("Training is not included in this build");
#endif
    }

    size_t SceneManager::refreshDatasetSidecars() {
        if (!hasDataset() && !scene_.hasTrainingData()) {
            return 0;
        }
        // Camera instances are shared without locking with an active Trainer
        // worker and its prefetch threads; never mutate mask paths mid-run.
        if (const auto* trainer_mgr = services().trainerOrNull();
            trainer_mgr &&
            (trainer_mgr->isTrainingActive() ||
             trainer_mgr->getState() == TrainingState::Stopping ||
             trainer_mgr->isCompletionPending())) {
            return 0;
        }

        std::filesystem::path dataset_path;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            dataset_path = dataset_path_;
        }
        std::string images_folder;
        if (const auto* params = services().paramsOrNull()) {
            const auto ds = params->copyDatasetConfig();
            if (dataset_path.empty()) {
                dataset_path = ds.data_path;
            }
            images_folder = ds.images;
        }
        if (dataset_path.empty()) {
            return 0;
        }

        auto cameras = scene_.getAllCameras();
        // Synchronized captures carry explicit mask paths in the manifest.
        std::erase_if(cameras, [](const auto& camera) { return camera && camera->capture_seconds().has_value(); });
        if (cameras.empty()) {
            return 0;
        }

        const auto associated = lfs::io::associate_dataset_masks(
            cameras,
            dataset_path,
            {.fail_on_ambiguous_mask = false, .images_folder = std::move(images_folder)},
            &mask_discovery_cache_);
        if (!associated) {
            LOG_WARN("Mask refresh failed: {}", associated.error().user_message());
            return 0;
        }

        if (associated->masks_bound > 0) {
            const size_t nodes_synced = scene_.syncCameraAssetPaths(true, /*transient=*/true);
            if (nodes_synced == 0) {
                scene_.notifyMutation(core::Scene::MutationType::CAMERA_MASK_CHANGED,
                                      /*transient=*/true);
            }
            LOG_INFO("Refreshed dataset masks: {} mask(s) bound", associated->masks_bound);
        }
        return associated->masks_bound;
    }

    namespace {
        [[nodiscard]] bool isSynchronizedColmapDatasetPath(const std::filesystem::path& path) {
            if (path.empty())
                return false;
            if (lfs::training::is_synchronized_colmap_capture_manifest(path))
                return true;
            return lfs::training::is_synchronized_colmap_capture_manifest(
                path / lfs::training::COLMAP_CAPTURE_TIMESTAMPS);
        }

        [[nodiscard]] std::pair<std::filesystem::path, std::filesystem::path>
        resolveCameraMaskLookupRoots(const std::filesystem::path& scene_dataset_path,
                                     const std::filesystem::path& config_data_path,
                                     const std::string& images_folder,
                                     const bool is_temporal) {
            const bool is_sync_colmap =
                isSynchronizedColmapDatasetPath(scene_dataset_path) ||
                isSynchronizedColmapDatasetPath(config_data_path);
            if (is_temporal && !is_sync_colmap)
                return {};
            const auto& effective_path =
                !scene_dataset_path.empty() ? scene_dataset_path : config_data_path;
            if (effective_path.empty())
                return {};
            const auto norm_root =
                lfs::io::normalize_absolute_dir_path(lfs::io::resolve_dataset_root(effective_path));
            const auto norm_images =
                (!norm_root.empty() && !images_folder.empty())
                    ? lfs::io::normalize_absolute_dir_path(
                          norm_root / lfs::core::utf8_to_path(images_folder))
                    : std::filesystem::path{};
            return {norm_root, norm_images};
        }
    } // namespace

    std::pair<std::filesystem::path, std::filesystem::path> SceneManager::cameraMaskLookupRoots() const {
        const auto* trainer_mgr = services().trainerOrNull();
        const bool is_temporal =
            hasTemporalCapture() ||
            (trainer_mgr && trainer_mgr->isTemporalTraining());

        std::filesystem::path dataset_path;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            dataset_path = dataset_path_;
        }
        std::filesystem::path config_data_path;
        std::string images_folder;
        if (const auto* params = services().paramsOrNull()) {
            const auto ds = params->copyDatasetConfig();
            config_data_path = ds.data_path;
            images_folder = ds.images;
        }
        return resolveCameraMaskLookupRoots(dataset_path, config_data_path, images_folder, is_temporal);
    }

    std::vector<std::string> SceneManager::cameraGroupKeys(
        const std::span<const std::shared_ptr<core::Camera>> cameras) const {
        const auto [norm_root, norm_images] = cameraMaskLookupRoots();
        auto keys = lfs::io::detail::resolve_camera_keys(cameras, norm_root, norm_images);
        keys.use_folders = std::set(keys.folders.begin(), keys.folders.end()).size() > 1;
        std::vector<std::string> names;
        names.reserve(cameras.size());
        for (size_t i = 0; i < cameras.size(); ++i)
            names.push_back(cameras[i] ? keys.key_for(i, *cameras[i]) : std::string{});
        return names;
    }

    std::vector<lfs::io::DatasetCameraGroup> SceneManager::getDatasetCameraGroups() const {
        if (!hasDataset() && !scene_.hasTrainingData())
            return {};
        const auto cameras_ptr = scene_.getAllCamerasCached();
        if (!cameras_ptr || cameras_ptr->empty())
            return {};
        const std::uint64_t camera_list_generation = scene_.cameraListGeneration();
        const auto [norm_root, norm_images] = cameraMaskLookupRoots();
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (cached_camera_groups_.valid &&
                cached_camera_groups_.camera_list_generation == camera_list_generation &&
                cached_camera_groups_.camera_count == cameras_ptr->size() &&
                cached_camera_groups_.norm_root == norm_root &&
                cached_camera_groups_.norm_images == norm_images) {
                return cached_camera_groups_.groups;
            }
        }
        auto groups = lfs::io::describe_dataset_camera_groups(*cameras_ptr, norm_root, norm_images);
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            cached_camera_groups_ = CameraGroupsCache{
                .camera_list_generation = camera_list_generation,
                .camera_count = cameras_ptr->size(),
                .norm_root = norm_root,
                .norm_images = norm_images,
                .groups = groups,
                .valid = true,
            };
        }
        return groups;
    }

    lfs::Status SceneManager::reconcileCameraMasksForConfigImport(
        const std::vector<lfs::core::param::CameraMaskSpec>& specs,
        const std::string& images_folder,
        const bool tolerate_invalid_specs) {
        const auto* trainer_mgr = services().trainerOrNull();
        if (trainer_mgr && !trainer_mgr->isDatasetEditable()) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::FailedPrecondition,
                .domain = lfs::ErrorDomain::App,
                .user_message = "Cannot edit camera masks while training is active or started",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }
        const bool is_temporal =
            hasTemporalCapture() ||
            (trainer_mgr && trainer_mgr->isTemporalTraining());

        std::filesystem::path dataset_path;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            dataset_path = dataset_path_;
        }
        std::filesystem::path config_data_path;
        if (const auto* params = services().paramsOrNull())
            config_data_path = params->copyDatasetConfig().data_path;
        const auto [norm_root, norm_images] = resolveCameraMaskLookupRoots(
            dataset_path, config_data_path, images_folder, is_temporal);
        const auto& effective_dataset_path =
            !dataset_path.empty() ? dataset_path : config_data_path;
        const bool is_sync_colmap =
            isSynchronizedColmapDatasetPath(dataset_path) ||
            isSynchronizedColmapDatasetPath(config_data_path);

        const auto cameras = scene_.getAllCameras();
        if (is_temporal && !is_sync_colmap && !specs.empty() && !tolerate_invalid_specs) {
            std::map<double, std::vector<std::shared_ptr<lfs::core::Camera>>> frames_by_time;
            for (const auto& cam : cameras) {
                if (cam && cam->capture_seconds().has_value())
                    frames_by_time[*cam->capture_seconds()].push_back(cam);
            }
            for (const auto& [seconds, frame_cameras] : frames_by_time) {
                const auto frame_keys = lfs::io::detail::resolve_camera_keys(frame_cameras, {}, {});
                if (const auto valid = lfs::io::detail::validate_camera_mask_selectors(
                        specs, frame_keys.present_folders, frame_keys.present_camera_ids,
                        effective_dataset_path);
                    !valid) {
                    return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::InvalidArgument,
                        .domain = lfs::ErrorDomain::IO,
                        .user_message = std::format("Frame at {:.6g}s: {}", seconds, valid.error().message),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                }
            }
        }
        auto synced = lfs::io::sync_camera_masks_on_cameras(
            cameras, specs, norm_root, norm_images, /*check_dimensions=*/true,
            tolerate_invalid_specs);
        if (!synced) {
            return lfs::Status::failure(lfs::make_error(lfs::ErrorInit{
                .code = lfs::ErrorCode::InvalidArgument,
                .domain = lfs::ErrorDomain::IO,
                .user_message = synced.error().message,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        }

        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (in_memory_dataset_backup_ &&
                (effective_dataset_path.empty() ||
                 lfs::io::paths_equivalent_or_lexically_equal(
                     in_memory_dataset_backup_->staging_root, effective_dataset_path))) {
                std::unordered_map<int, std::vector<std::filesystem::path>> extras_by_uid;
                extras_by_uid.reserve(cameras.size());
                for (const auto& cam : cameras) {
                    if (cam)
                        extras_by_uid.emplace(cam->uid(), cam->extra_mask_paths());
                }
                for (auto& snap : in_memory_dataset_backup_->cameras) {
                    if (const auto it = extras_by_uid.find(snap.uid); it != extras_by_uid.end())
                        snap.extra_mask_paths = it->second;
                }
            }
        }

        const size_t nodes_synced = scene_.syncCameraAssetPaths(true, /*transient=*/false);
        if (nodes_synced == 0) {
            scene_.notifyMutation(core::Scene::MutationType::CAMERA_MASK_CHANGED,
                                  /*transient=*/false);
        }
        return {};
    }

    void SceneManager::reconcileAutoMaskModeAfterConfigImport() const {
        auto* params = services().paramsOrNull();
        if (!params)
            return;
        const bool has_camera_masks = !params->copyDatasetConfig().camera_masks.empty();
        const auto image_masks = findImageMasks(scene_);
        params->syncCameraMaskAutoMode(has_camera_masks, image_masks.file, image_masks.alpha);
    }

    lfs::Status SceneManager::setDatasetCameraMasks(
        std::vector<lfs::core::param::CameraMaskSpec> specs,
        const bool tolerate_invalid_specs) {
        auto* params = services().paramsOrNull();
        const std::string images_folder = params ? params->copyDatasetConfig().images : std::string{};
        if (auto status = reconcileCameraMasksForConfigImport(
                specs, images_folder, tolerate_invalid_specs);
            !status) {
            return status;
        }

        commitDatasetCameraMasks(std::move(specs));
        return {};
    }

    void SceneManager::commitDatasetCameraMasks(std::vector<lfs::core::param::CameraMaskSpec> specs) {
        if (auto* params = services().paramsOrNull()) {
            params->setDatasetCameraMasks(std::move(specs));
            reconcileAutoMaskModeAfterConfigImport();
            params->markDirty();
        }
        scene_.notifyMutation(core::Scene::MutationType::CAMERA_TRAINING_CHANGED);
    }

    std::vector<lfs::core::param::CameraMaskSpec> SceneManager::getDatasetCameraMasks() const {
        const auto* params = services().paramsOrNull();
        return params ? params->copyDatasetConfig().camera_masks
                      : std::vector<lfs::core::param::CameraMaskSpec>{};
    }

    void SceneManager::setDatasetCameraMasksAfterCameraEdit(
        std::vector<lfs::core::param::CameraMaskSpec> specs) {
        const auto* trainer_mgr = services().trainerOrNull();
        if (trainer_mgr && !trainer_mgr->isDatasetEditable()) {
            // The cameras of a started run keep their masks; the next run reads the new list.
            commitDatasetCameraMasks(std::move(specs));
            return;
        }
        if (const auto status = setDatasetCameraMasks(std::move(specs), /*tolerate_invalid_specs=*/true); !status)
            LOG_ERROR("Could not update the camera masks: {}", lfs::format_for_developer(status.error()));
    }

    void SceneManager::pruneMasksOfRemovedCameras() {
        auto specs = getDatasetCameraMasks();
        if (specs.empty())
            return;
        const auto [norm_root, norm_images] = cameraMaskLookupRoots();
        const size_t dropped = lfs::io::prune_orphaned_camera_masks(
            specs, scene_.getAllCameras(), norm_root, norm_images);
        if (dropped == 0)
            return;
        LOG_INFO("Dropped {} camera mask(s) of deleted cameras", dropped);
        setDatasetCameraMasksAfterCameraEdit(std::move(specs));
    }

    void SceneManager::replayDatasetCameraMaskEdit(
        const std::vector<lfs::core::param::CameraMaskSpec>& from,
        const std::vector<lfs::core::param::CameraMaskSpec>& to) {
        auto specs = getDatasetCameraMasks();
        if (specs == to)
            return;
        if (specs == from) {
            specs = to;
        } else {
            std::erase_if(specs, [&](const auto& mask) {
                return std::ranges::contains(from, mask) && !std::ranges::contains(to, mask);
            });
            for (const auto& mask : to) {
                if (!std::ranges::contains(from, mask) && !std::ranges::contains(specs, mask))
                    specs.push_back(mask);
            }
        }
        setDatasetCameraMasksAfterCameraEdit(std::move(specs));
    }

#if LFS_BUILD_TRAINER
    SceneManager::PreparedTrainingCheckpoint SceneManager::prepareTrainingCheckpoint(
        std::unique_ptr<core::Scene> stage, const std::filesystem::path& path,
        const lfs::core::param::TrainingParameters& params, const std::stop_token stop) {
        auto prepared = restoreTrainingCheckpoint(path, params, [&]() -> core::Scene& { return *stage; }, true, stop);
        // The scene and trainer join the graphics thread only after worker GPU work settles.
        lfs::core::gpu_device_barrier(lfs::core::default_gpu_backend());
        stage->installRestoreSelectionState({});
        prepared.scene = std::move(stage);
        return prepared;
    }

    SceneManager::PreparedTrainingCheckpoint SceneManager::restoreTrainingCheckpoint(
        const std::filesystem::path& path, const lfs::core::param::TrainingParameters& params,
        const std::function<core::Scene&()>& acquire_scene, const bool staged, const std::stop_token stop) {
        LOG_TIMER("SceneManager::restoreTrainingCheckpoint");
        const lfs::core::GpuBackend training_backend = lfs::core::default_gpu_backend();
        const lfs::core::GpuBackendScope backend(training_backend);
        const auto check_cancelled = [&] {
            if (stop.stop_requested())
                throw std::runtime_error("Checkpoint restore cancelled");
        };
        const auto check_cancelled_after_gpu_work = [&] {
            if (!stop.stop_requested())
                return;
            // Keep the staged tensors alive until their GPU work has settled.
            try {
                lfs::core::gpu_device_barrier(training_backend);
            } catch (const std::exception& error) {
                LOG_WARN("Checkpoint cancellation GPU drain failed: {}", error.what());
            }
            check_cancelled();
        };
        check_cancelled();

        const auto header_result = lfs::core::load_checkpoint_header(path);
        if (!header_result) {
            throw std::runtime_error("Failed to load checkpoint header: " + header_result.error());
        }
        const int checkpoint_iteration = header_result->iteration;

        auto params_result = lfs::core::load_checkpoint_params(path);
        if (!params_result) {
            throw std::runtime_error("Failed to load checkpoint params: " + params_result.error());
        }
        auto checkpoint_params = *params_result;
        // Standalone checkpoints load their cameras from a disk dataset.
        checkpoint_params.dataset.colmap_from_scene = false;
        const auto saved_dataset_root = lfs::io::resolve_dataset_root(checkpoint_params.dataset.data_path);
        const auto saved_images_folder = checkpoint_params.dataset.images;

        checkpoint_params.no_download = params.no_download;

        // Explicit path and parameter overrides
        if (!params.dataset.data_path.empty()) {
            checkpoint_params.dataset.data_path = params.dataset.data_path;
        }
        if (!params.dataset.output_path.empty()) {
            checkpoint_params.dataset.output_path = params.dataset.output_path;
        }
        checkpoint_params.overrides = params.overrides;
        lfs::core::param::apply_explicit_training_overrides(
            checkpoint_params, checkpoint_params.overrides);
        if (!checkpoint_params.overrides.has_dataset_key("camera_masks")) {
            const auto effective_root = lfs::io::resolve_dataset_root(checkpoint_params.dataset.data_path);
            lfs::io::rebase_camera_mask_specs(
                checkpoint_params.dataset.camera_masks, saved_dataset_root, effective_root);
            if (!effective_root.empty() && checkpoint_params.dataset.images != saved_images_folder) {
                lfs::io::rebase_camera_mask_specs(
                    checkpoint_params.dataset.camera_masks,
                    effective_root / lfs::core::utf8_to_path(saved_images_folder),
                    effective_root / lfs::core::utf8_to_path(checkpoint_params.dataset.images));
            }
        }
        if (const auto cm_error = lfs::core::param::resolve_camera_mask_mode(
                checkpoint_params, checkpoint_params.overrides.has_optimization_key("mask_mode"));
            !cm_error.empty()) {
            throw std::runtime_error(cm_error);
        }

        if (checkpoint_params.dataset.data_path.empty()) {
            throw std::runtime_error("Checkpoint has no dataset path and none provided");
        }
        if (!lfs::core::native_fs::exists(checkpoint_params.dataset.data_path)) {
            throw std::runtime_error("Dataset path does not exist: " +
                                     lfs::core::path_to_utf8(checkpoint_params.dataset.data_path));
        }

        if (const auto unavailable = lfs::training::unavailable_training_reason(
                checkpoint_params, training_backend,
                lfs::training::training_loader_dependencies(checkpoint_params))) {
            throw std::runtime_error(*unavailable);
        }

        // Validate dataset structure before clearing
        const auto validation_result = lfs::training::validateDatasetPath(checkpoint_params);
        if (!validation_result) {
            throw std::runtime_error("Failed to load training data: " + validation_result.error());
        }

        // Parse the checkpoint's dataset before discarding the current scene.
        // Its model replaces initialization data after the dataset is installed.
        auto load_params = checkpoint_params;
        load_params.init_path = std::nullopt;
        load_params.resume_checkpoint = path;
        check_cancelled();
        auto prepared = lfs::training::loadTrainingData(load_params, stop);
        if (!prepared) {
            throw std::runtime_error("Failed to load training data: Failed to load dataset: " +
                                     prepared.error().format());
        }

        check_cancelled_after_gpu_work();
        auto& scene = acquire_scene();
        const auto load_result = lfs::training::applyLoadResultToScene(load_params, scene, std::move(*prepared));
        if (!load_result) {
            throw std::runtime_error("Failed to load training data: " + load_result.error());
        }

        for (const auto* node : scene.getNodes()) {
            if (node->type == lfs::core::NodeType::CAMERA && node->camera &&
                std::ranges::contains(checkpoint_params.disabled_camera_uids, node->camera->uid())) {
                scene.setCameraTrainingEnabled(node->name, false);
            }
        }

        // Remove POINTCLOUD node (checkpoint model replaces it)
        for (const auto* node : scene.getNodes()) {
            if (node->type == lfs::core::NodeType::POINTCLOUD) {
                scene.removeNode(node->name, false);
                break;
            }
        }

        // Staging runs off-thread, so it must not import or destroy Vulkan external buffers.
        auto tensor_allocator = staged ? core::SplatTensorAllocator{} : makeViewerSplatTensorAllocator();
        check_cancelled_after_gpu_work();
        auto splat_result = lfs::core::load_checkpoint_splat_data(path, tensor_allocator);
        if (!splat_result) {
            throw std::runtime_error("Failed to load checkpoint SplatData: " + splat_result.error());
        }

        auto splat_data = std::make_unique<lfs::core::SplatData>(std::move(*splat_result));
        const size_t num_gaussians = splat_data->size();
        constexpr const char* MODEL_NAME = "Model";

        scene.setTrainingModel(std::move(splat_data), MODEL_NAME);

        check_cancelled_after_gpu_work();
        auto trainer = std::make_unique<lfs::training::Trainer>(scene);
        trainer->setSplatTensorAllocator(tensor_allocator);
        const auto init_result = trainer->initialize(load_params, {}, std::nullopt, staged);
        if (!init_result) {
            throw std::runtime_error("Failed to initialize trainer: " + init_result.error());
        }
        // initialize() has already restored resume_checkpoint, propagating load
        // errors. Report the parameters it runs with, but keep the caller's paths.
        auto effective_params = trainer->getParams();
        effective_params.init_path = checkpoint_params.init_path;
        effective_params.resume_checkpoint = checkpoint_params.resume_checkpoint;

        return {nullptr, std::move(trainer), std::move(effective_params), checkpoint_iteration, num_gaussians};
    }

    lfs::core::param::TrainingParameters SceneManager::loadCheckpointForTraining(
        const std::filesystem::path& path, const lfs::core::param::TrainingParameters& overrides) {
        core::Scene::Transaction transaction(scene_);
        auto prepared = restoreTrainingCheckpoint(path, overrides, [&]() -> core::Scene& {
            auto* const manager = services().trainerOrNull();
            if (!manager)
                throw std::runtime_error("No trainer manager available");
            if (!manager->clearTrainer())
                throw std::runtime_error("Previous training worker is still stopping");
            if (!clear())
                throw std::runtime_error("Failed to clear existing scene");
            return scene_; }, false);
        installTrainingCheckpoint(path, prepared);
        return std::move(prepared.params);
    }

    void SceneManager::commitTrainingCheckpoint(
        const std::filesystem::path& path, PreparedTrainingCheckpoint prepared) {
        LOG_TIMER("SceneManager::commitTrainingCheckpoint");
        const lfs::core::GpuBackend training_backend = lfs::core::default_gpu_backend();
        const lfs::core::GpuBackendScope backend(training_backend);

        auto* const manager = services().trainerOrNull();
        if (!manager || manager->hasTrainer() || !isEmpty())
            throw std::runtime_error("Scene changed before the startup checkpoint was ready");

        // The worker prepares ordinary GPU tensors. Import viewer-external storage on
        // the viewer thread while the scene is still private, so a failed migration
        // leaves the live scene untouched. Keep float SH in external storage too.
        auto allocator = makeViewerSplatTensorAllocator(/*preserve_float_shN=*/true);
        if (allocator) {
            auto* const model = prepared.scene->getTrainingModel();
            if (!model)
                throw std::runtime_error("Checkpoint restore stage has no training model");
            if (auto result = lfs::training::migrateTrainingModelToAllocator(prepared.params, *model, allocator);
                !result) {
                throw std::runtime_error(result.error());
            }
            lfs::core::gpu_device_barrier(training_backend);
        }
        auto retired = scene_.commitRestoreStage(std::move(prepared.scene));
        try {
            core::Scene::Transaction transaction(scene_);
            scene_.notifyMutation(core::Scene::MutationType::NODE_ADDED);
            scene_.notifyMutation(core::Scene::MutationType::CAMERA_TRAINING_CHANGED);
            prepared.trainer->adoptRestoredScene(scene_);
            prepared.trainer->setSplatTensorAllocator(std::move(allocator));
            installTrainingCheckpoint(path, prepared);
        } catch (const std::exception&) {
            // Admission required an empty scene. Release the trainer before
            // discarding tensors, including when installation had not moved it yet.
            prepared.trainer.reset();
            if (!replaceScene(false, true))
                LOG_ERROR("Could not clear the scene after a failed startup checkpoint installation");
            throw;
        }
        try {
            if (auto* const trainer = manager->getTrainer())
                trainer->publishInitialTrainingState(true);
        } catch (const std::exception& e) {
            LOG_WARN("Checkpoint restored, but publishing its initial training state failed: {}", e.what());
        }
    }

    void SceneManager::installTrainingCheckpoint(
        const std::filesystem::path& path, PreparedTrainingCheckpoint& prepared) {
        selection_.invalidateNodeMask();
        auto* const manager = services().trainerOrNull();
        assert(manager);
        const auto checkpoint_iteration = prepared.iteration;
        const auto num_gaussians = prepared.num_gaussians;
        cached_params_ = prepared.params;
        auto checkpoint_params = prepared.params;
        checkpoint_params.init_path = std::nullopt;
        checkpoint_params.resume_checkpoint = path;
        manager->setScene(&scene_);
        manager->setTrainerFromCheckpoint(std::move(prepared.trainer), checkpoint_iteration);

        // Keep the viewer's editable state aligned with the restored trainer state.
        if (auto* param_mgr = services().paramsOrNull()) {
            param_mgr->importTrainingParams(checkpoint_params);
        }

        LOG_INFO("Checkpoint loaded: {} gaussians, iteration {}", num_gaussians, checkpoint_iteration);

        finalizeDatasetSceneLoad(
            checkpoint_params.dataset.data_path,
            path,
            state::SceneLoaded::Type::Checkpoint,
            num_gaussians,
            checkpoint_iteration);

        ui::PointCloudModeChanged{.enabled = false, .voxel_size = DEFAULT_VOXEL_SIZE}.emit();
        selectNode(scene_.getTrainingModelNodeId());
        ui::FocusTrainingPanel{}.emit();
    }
#else
    namespace {
        constexpr const char* kTrainingNotBuilt =
            "Training is not included in this build; open the checkpoint for viewing instead";
    }

    SceneManager::PreparedTrainingCheckpoint SceneManager::prepareTrainingCheckpoint(
        std::unique_ptr<core::Scene>, const std::filesystem::path&,
        const lfs::core::param::TrainingParameters&, std::stop_token) {
        throw std::runtime_error(kTrainingNotBuilt);
    }

    lfs::core::param::TrainingParameters SceneManager::loadCheckpointForTraining(
        const std::filesystem::path&, const lfs::core::param::TrainingParameters&) {
        throw std::runtime_error(kTrainingNotBuilt);
    }

    void SceneManager::commitTrainingCheckpoint(const std::filesystem::path&, PreparedTrainingCheckpoint) {
        throw std::runtime_error(kTrainingNotBuilt);
    }
#endif

    bool SceneManager::clear(const bool internal_import) {
        LOG_DEBUG("Clearing scene");

        // Check if clearing is allowed via state machine
        if (!canClearScene()) {
            if (const auto* const trainer = services().trainerOrNull()) {
                LOG_WARN("Cannot clear scene: {}",
                         trainer->getActionBlockedReason(TrainingAction::ClearScene));
                return false;
            }
        }
        op::undoHistory().clear();
        // Without history no streamed node can be restored; deleting the last node
        // resets through replaceScene() directly and keeps them for undo.
        forgetTileStreams();
        return replaceScene(false, internal_import);
    }

    bool SceneManager::hasTemporalCapture() const {
        return std::ranges::any_of(*scene_.getAllCamerasCached(), [](const auto& camera) {
            return camera && camera->capture_seconds().has_value();
        });
    }

    bool SceneManager::canDetachTrainingMotion() const {
#if LFS_BUILD_TRAINER
        if (const auto* manager = services().trainerOrNull(); manager && manager->getTrainer())
            return !manager->getTrainer()->isTemporalTraining() || (manager->getTrainer()->isInitialized() && scene_.getTrainingModel());
#endif
        const auto* model = scene_.getTrainingModel();
        return !model || ((!model->temporal_time_range || model->has_temporal_motion()) && !hasTemporalCapture());
    }

    void SceneManager::switchToEditMode() {
        if (!canDetachTrainingMotion()) {
            LOG_WARN("Cannot detach temporal training motion in Edit Mode");
            return;
        }
        if (content_type_ != ContentType::Dataset) {
            LOG_WARN("switchToEditMode: not in dataset mode");
            return;
        }

        auto* model_node = scene_.getNodeByUuid(scene_.getTrainingModelNodeUuid());
        if (!model_node || !model_node->model) {
            LOG_WARN("switchToEditMode: no training model");
            return;
        }
        if (auto* gui = services().guiOrNull();
            gui && gui->asyncTasks().deferSceneReplacement([this] { switchToEditMode(); }))
            return;

        std::unique_ptr<AppearanceTensorModel> appearance;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> early_stop_skybox;
        lfs::core::SkyboxShellOptions early_stop_shell_opts;
        auto* trainer_mgr = services().trainerOrNull();
        lfs::training::Trainer* trainer = nullptr;
#if LFS_BUILD_TRAINER
        if (trainer_mgr) {
            if (trainer_mgr->isPaused()) {
                if (auto* active_trainer = trainer_mgr->getTrainer()) {
                    active_trainer->request_resume();
                }
            }
            if (trainer_mgr->isTrainingActive()) {
                trainer_mgr->stopTraining();
            }
            if (!trainer_mgr->waitForCompletion()) {
                LOG_ERROR("switchToEditMode deferred while the training worker is still stopping");
                return;
            }
            trainer = trainer_mgr->getTrainer();
            if (trainer && trainer->hasPPISP()) {
                const auto* ppisp = trainer->getPPISP();
                const auto* pool = trainer->hasPPISPController() ? trainer->getPPISPControllerPool() : nullptr;
                lfs::training::PPISPFileHeader header;
                header.num_cameras = ppisp->num_cameras();
                header.num_frames = ppisp->num_frames();
                header.flags = pool ? static_cast<uint32_t>(lfs::training::PPISPFileFlags::HAS_CONTROLLER) : 0;
                std::stringstream bytes(std::ios::in | std::ios::out | std::ios::binary);
                bytes.write(reinterpret_cast<const char*>(&header), sizeof(header));
                ppisp->serialize_inference(bytes);
                if (pool)
                    pool->serialize_inference(bytes);
                bytes.seekg(0);
                auto loaded = AppearanceTensorModel::load(bytes, core::default_gpu_backend(),
                                                          ppisp->camera_index(ppisp->majority_camera_id()));
                if (!loaded) {
                    LOG_ERROR("Cannot preserve appearance in edit mode: {}", lfs::format_for_developer(loaded.error()));
                    return;
                }
                appearance = std::move(*loaded);
            }
            if (trainer && trainer->skybox_active()) {
                if (trainer->getParams().optimization.export_sky_shell) {
                    early_stop_skybox = trainer->skybox_snapshot();
                    early_stop_shell_opts = trainer->export_shell_options();
                }
            }
        }
#endif

        model_node = scene_.getNodeByUuid(scene_.getTrainingModelNodeUuid());
        if (!model_node || !model_node->model) {
            LOG_WARN("switchToEditMode: no training model after stopping trainer");
            return;
        }

        std::shared_ptr<const std::vector<core::TemporalSplatRow>> motion;
        std::optional<core::TemporalSplatTimeRange> range;
#if LFS_BUILD_TRAINER
        if (trainer && trainer->isTemporalTraining()) {
            range = trainer->temporal_observation_range();
            auto rows = training::captureTemporalSplatRows(*trainer);
            if (!range || !rows || rows->size() != model_node->model->size()) {
                LOG_ERROR("Cannot detach temporal training without its motion and capture range");
                return;
            }
            motion = std::make_shared<const std::vector<core::TemporalSplatRow>>(std::move(*rows));
        }
#endif

        if (trainer && !prepareSplatDataForEditMode(*model_node->model)) {
            return;
        }

        if (services().sceneOrNull() == this &&
            op::operators().activeModalId() == op::to_string(op::BuiltinOp::AlignPickPoint)) {
            op::operators().cancelModalOperator();
        }

        core::Scene::Transaction txn(scene_);

        // Preserve the model's world transform so the trained model
        // appears at the same position/orientation in edit mode as it
        // did during training (rendering uses getWorldTransform).
        const glm::mat4 old_model_world =
            scene_.getWorldTransform(model_node->id);

        struct PreservedSplatNode {
            std::string name;
            std::unique_ptr<lfs::core::SplatData> model;
            glm::mat4 world_transform{1.0f};
            bool visible = true;
            bool locked = false;
        };
        std::vector<PreservedSplatNode> preserved_extra_splats;
        bool has_preserved_background = false;
        bool skybox_handle_visible = true;
        bool skybox_handle_locked = false;
        for (const auto* node : scene_.getNodes()) {
            if (!node || node->id == model_node->id || node->type != core::NodeType::SPLAT) {
                continue;
            }
            if (lfs::core::is_skybox_handle(*node)) {
                skybox_handle_visible = node->visible;
                skybox_handle_locked = node->locked;
                continue;
            }
            if (!node->model) {
                continue;
            }
            const bool is_bg = lfs::core::is_skybox_background_node_name(node->name);
            if (is_bg) {
                has_preserved_background = true;
            }
            preserved_extra_splats.push_back({
                .name = is_bg ? std::string(lfs::core::kSkysphereNodeName) : node->name,
                .model = nullptr,
                .world_transform = scene_.getWorldTransform(node->id),
                .visible = node->visible,
                .locked = node->locked,
            });
        }

        if (trainer_mgr) {
            if (!trainer_mgr->clearTrainer()) {
                LOG_ERROR("switchToEditMode deferred while the training worker still owns the trainer");
                return;
            }
        }

        // Keep the model owned by the scene until trainer teardown succeeds:
        // a deferred clear must not destroy it through a local unique_ptr.
        auto splat_data = std::move(model_node->model);
        const auto edit_splat_allocator = makeViewerSplatTensorAllocator();
        for (auto& extra : preserved_extra_splats) {
            auto* node = scene_.getMutableNode(extra.name);
            if (!node && extra.name == lfs::core::kSkysphereNodeName) {
                node = scene_.getMutableNode(std::string(lfs::core::kLegacySkyboxBackgroundNodeName));
            }
            if (node && node->model) {
                extra.model = std::move(node->model);
                if (edit_splat_allocator && !lfs::io::splatTensorsRendererReady(*extra.model)) {
                    if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*extra.model, edit_splat_allocator); !migrated) {
                        LOG_WARN("Preserved splat edit-mode migration skipped for '{}': {}", extra.name, migrated.error().format());
                    }
                }
            }
        }
        if (motion) {
            splat_data->temporal_rows = std::move(motion);
            splat_data->temporal_time_range = range;
        }
        // Edit mode has no training left to guide: the noise infill ends here, as in every export.
        try {
            if (auto without_noise = lfs::core::without_noise_infill(*splat_data)) {
                *splat_data = std::move(*without_noise);
                const auto splat_allocator = makeViewerSplatTensorAllocator();
                if (splat_allocator && !lfs::io::splatTensorsRendererReady(*splat_data)) {
                    if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*splat_data, splat_allocator); !migrated)
                        throw std::runtime_error(migrated.error().format());
                }
            }
        } catch (const std::exception& e) {
            LOG_ERROR("Edit mode keeps the noise infill: {}", e.what());
        }

        // Materialize the learned skysphere as a separate Skysphere node alongside the foreground model,
        // contracting any distant splats smoothly inside the sphere rather than pruning them.
        if (!has_preserved_background && early_stop_skybox &&
            lfs::core::skybox_snapshot_is_non_black(*early_stop_skybox)) {
            try {
                if (auto bg_shell = lfs::core::build_skybox_shell_splat_data(*early_stop_skybox, splat_data.get(), early_stop_shell_opts)) {
                    const auto splat_allocator = makeViewerSplatTensorAllocator();
                    try {
                        const auto bounds = lfs::core::compute_skybox_shell_bounds_from_shell(*bg_shell);
                        if (auto inside = bounds ? lfs::core::with_splats_inside_skybox(*splat_data, *bounds) : std::nullopt) {
                            *splat_data = std::move(*inside);
                            if (splat_allocator && !lfs::io::splatTensorsRendererReady(*splat_data)) {
                                if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*splat_data, splat_allocator); !migrated) {
                                    LOG_WARN("Skysphere-fitted edit-mode migration skipped: {}", migrated.error().format());
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        LOG_ERROR("Edit mode keeps unfitted splats outside skysphere: {}", e.what());
                    }
                    if (splat_allocator && !lfs::io::splatTensorsRendererReady(*bg_shell)) {
                        if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*bg_shell, splat_allocator); !migrated) {
                            LOG_WARN("Skysphere edit-mode migration skipped: {}", migrated.error().format());
                        }
                    }
                    preserved_extra_splats.push_back({
                        .name = std::string(lfs::core::kSkysphereNodeName),
                        .model = std::move(bg_shell),
                        .world_transform = old_model_world,
                        .visible = skybox_handle_visible,
                        .locked = skybox_handle_locked,
                    });
                    has_preserved_background = true;
                }
            } catch (const std::exception& e) {
                LOG_ERROR("Edit mode skipped skysphere materialization: {}", e.what());
            }
        } else if (has_preserved_background) {
            for (const auto& extra : preserved_extra_splats) {
                if (lfs::core::is_skybox_background_node_name(extra.name) && extra.model) {
                    try {
                        if (const auto bounds = lfs::core::compute_skybox_shell_bounds_from_shell(*extra.model)) {
                            const glm::mat4 model_to_bg = glm::inverse(extra.world_transform) * old_model_world;
                            if (auto inside = lfs::core::with_splats_inside_skybox(*splat_data, *bounds, model_to_bg)) {
                                *splat_data = std::move(*inside);
                                const auto splat_allocator = makeViewerSplatTensorAllocator();
                                if (splat_allocator && !lfs::io::splatTensorsRendererReady(*splat_data)) {
                                    if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*splat_data, splat_allocator); !migrated) {
                                        LOG_WARN("Skysphere-fitted edit-mode migration skipped: {}", migrated.error().format());
                                    }
                                }
                            }
                        }
                    } catch (const std::exception& e) {
                        LOG_ERROR("Edit mode keeps unfitted splats outside skysphere: {}", e.what());
                    }
                    break;
                }
            }
        }

        size_t num_gaussians = splat_data->size();

        scene_.clear();
        if (edit_splat_allocator) {
            scene_.setCombinedModelAllocator(edit_splat_allocator);
        }
        last_skybox_sync_trainer_ = nullptr;
        last_skybox_sync_revision_ = 0;
        {
            std::lock_guard lock(state_mutex_);
            splat_paths_.clear();
        }

        constexpr const char* MODEL_NAME = "Trained Model";
        const core::NodeId edit_model_id = scene_.addSplat(MODEL_NAME, std::move(splat_data));
        assert(edit_model_id != core::NULL_NODE);
        scene_.markPayloadDiverged(edit_model_id);
        selectNode(edit_model_id);

        // Restore the world transform
        scene_.setNodeTransform(edit_model_id, old_model_world);

        for (auto& extra : preserved_extra_splats) {
            if (!extra.model) {
                continue;
            }
            const size_t extra_size = extra.model->size();
            const core::NodeId extra_id = scene_.addSplat(extra.name, std::move(extra.model));
            if (extra_id != core::NULL_NODE) {
                scene_.markPayloadDiverged(extra_id);
                scene_.setNodeTransform(extra_id, extra.world_transform);
                scene_.setNodeVisibility(extra_id, extra.visible);
                scene_.setNodeLocked(extra.name, extra.locked);
                if (extra.visible) {
                    num_gaussians += extra_size;
                }
            }
        }
        if (has_preserved_background) {
            if (auto* rm = services().renderingOrNull()) {
                rm->deactivateAutoSkyboxMode();
            }
        }

        if (appearance) {
            setAppearanceModel(std::move(appearance));
        }

        {
            std::lock_guard lock(state_mutex_);
            content_type_ = ContentType::SplatFiles;
            dataset_path_.clear();
            colmap_export_source_.reset();
        }

        state::SceneLoaded{
            .scene = nullptr,
            .path = {},
            .type = state::SceneLoaded::Type::PLY,
            .num_gaussians = num_gaussians}
            .emit();

        op::undoHistory().clear();
        LOG_INFO("Switched to Edit Mode: {} gaussians", num_gaussians);
    }

    void SceneManager::showDatasetPointCloud() {
        const auto num_points = visiblePointCloudPointCount(scene_);
        const auto count = num_points > 0 ? num_points : scene_.getTrainingModelGaussianCount();
        if (count > 0) {
            ui::PointCloudModeChanged{
                .enabled = true,
                .voxel_size = computeDatasetPointCloudVoxelSize(scene_, count)}
                .emit();
        }
    }

    void SceneManager::syncLearnedSkyboxNode() {
        const auto* trainer_mgr = services().trainerOrNull();
        const auto* trainer = (trainer_mgr && trainer_mgr->hasTrainer()) ? trainer_mgr->getTrainer() : nullptr;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> snap;
#if LFS_BUILD_TRAINER
        if (trainer && trainer->skybox_active()) {
            snap = trainer->skybox_snapshot();
        }
#endif
        const bool want_handle = snap && lfs::core::skybox_snapshot_is_non_black(*snap);
        const std::uint64_t snap_revision = want_handle ? snap->revision : 0;
        const auto* existing = lfs::core::find_skybox_background_node(scene_);
        const bool has_handle = existing && lfs::core::is_skybox_handle(*existing);
        const bool has_shell = existing && !has_handle;

        if (trainer == last_skybox_sync_trainer_ &&
            snap_revision == last_skybox_sync_revision_ &&
            want_handle == has_handle &&
            !(trainer && has_shell)) {
            return;
        }

        bool mutated = false;
        if (trainer) {
            if (want_handle) {
                if (!has_handle) {
                    mutated = lfs::core::upsert_skybox_handle_node(scene_) != lfs::core::NULL_NODE;
                }
            } else if (has_handle) {
                scene_.removeNodeById(existing->id, false);
                mutated = true;
            }
        } else if (has_handle) {
            scene_.removeNodeById(existing->id, false);
            mutated = true;
        }

        last_skybox_sync_trainer_ = trainer;
        last_skybox_sync_revision_ = snap_revision;

        if (mutated) {
            state::SceneChanged{
                .mutation_flags = static_cast<std::uint32_t>(core::Scene::MutationType::MODEL_CHANGED)}
                .emit();
            if (auto* rm = services().renderingOrNull()) {
                rm->markDirty(DirtyFlag::ALL, FrameReason::SceneChange);
            }
        }
    }

    bool SceneManager::learnedSkyboxVisible() const {
        const auto* bg = lfs::core::find_skybox_background_node(scene_);
        const auto* trainer_mgr = services().trainerOrNull();
        const bool has_trainer = trainer_mgr && trainer_mgr->hasTrainer();
        if (has_trainer) {
            if (bg && lfs::core::is_skybox_handle(*bg)) {
                return scene_.isNodeEffectivelyVisible(bg->id);
            }
            return !(bg && bg->model);
        }
        return !(bg && bg->model);
    }

    const core::SceneNode* SceneManager::temporalTrainingModelNode() const {
        const auto* manager = getTrainerManager();
        if (!manager || !manager->isTemporalTraining())
            return nullptr;
        return scene_.getNode(scene_.getTrainingModelNodeName());
    }

    std::string SceneManager::temporalSplatExportError(const core::ExportFormat format, const std::span<const std::string> node_names, const core::TemporalExportOptions& options) const {
        const auto unavailable = [] { return std::string(LOC("scene.temporal_operation_unavailable")); };
        const bool is_gallery_format = format == core::ExportFormat::GALLERY_SCENE ||
                                       format == core::ExportFormat::GALLERY_SOG ||
                                       format == core::ExportFormat::GALLERY_SSOG ||
                                       format == core::ExportFormat::GALLERY_SPZ;
        if (is_gallery_format)
            return hasVisibleTemporalSplats() ? unavailable() : std::string{};
        if (format == core::ExportFormat::COLMAP)
            return {};
        const auto* live = temporalTrainingModelNode();
        size_t count = 0;
        bool temporal = false;
        for (const auto& name : node_names) {
            const auto* node = scene_.getNode(name);
            if (node && node->type == core::NodeType::SPLAT && node->model) {
                if (node == live || (node->model->temporal_time_range && !node->model->has_temporal_motion()))
                    return unavailable();
                const auto& timeline = node->model->playback_timeline;
                if (format == core::ExportFormat::PLY && timeline && timeline->requires_clip_playback() &&
                    (!options.opacity_tolerance || !io::temporal_ply_can_omit_cutoff(*timeline, *options.opacity_tolerance)))
                    return unavailable();
                ++count;
                temporal |= node->model->has_temporal_motion();
                if ((format == core::ExportFormat::TRIGSBIN || format == core::ExportFormat::ASOG) && node->model->has_temporal_motion()) {
                    if (const auto clock = io::temporal_export_clock(*node->model, options.fps); !clock)
                        return clock.error().message;
                    if (format == core::ExportFormat::ASOG) {
                        if (auto reason = io::asog_clip_rejection(*node->model); !reason.empty())
                            return reason;
                        if (auto reason = io::asog_opacity_rejection(*node->model, options.opacity_tolerance.value_or(0.0)); !reason.empty())
                            return reason;
                    } else if (timeline) {
                        if (auto reason = io::trigsbin_clip_rejection(*timeline); !reason.empty())
                            return reason;
                    }
                }
            }
        }
        if (format == core::ExportFormat::TRIGSBIN || format == core::ExportFormat::ASOG)
            return !temporal || count != 1 ? unavailable() : std::string{};
        return temporal && (format != core::ExportFormat::PLY || count != 1) ? unavailable() : std::string{};
    }

    bool SceneManager::isTemporalSplatExportBlocked(const core::ExportFormat format, const std::span<const std::string> node_names, const core::TemporalExportOptions& options) const {
        return !temporalSplatExportError(format, node_names, options).empty();
    }

    bool SceneManager::hasVisibleTemporalSplats() const {
        if (const auto* live = temporalTrainingModelNode(); live && live->model && scene_.isNodeEffectivelyVisible(live->id))
            return true;
        std::lock_guard lock(state_mutex_);
        const auto generation = scene_.renderGeneration();
        if (visible_temporal_generation_ != generation) {
            visible_temporal_model_ = scene_.hasVisibleTemporalSplats();
            visible_temporal_generation_ = generation;
        }
        return visible_temporal_model_;
    }

    bool SceneManager::shouldUseCombinedModelForDataset() const {
        if (const auto* const trainer = services().trainerOrNull()) {
            const auto state = trainer->getState();
            if (state == TrainingState::Starting || state == TrainingState::Running ||
                state == TrainingState::Stopping) {
                return false;
            }
        }
        size_t splat_node_count = 0;
        for (const auto* node : scene_.getNodes()) {
            if (node && node->type == core::NodeType::SPLAT && node->model && node->model->size() > 0) {
                if (++splat_node_count > 1 ||
                    (node->model->has_temporal_motion() && !scene_.getTrainingModel() &&
                     scene_.isNodeEffectivelyVisible(node->id))) {
                    return true;
                }
            }
        }
        return false;
    }

    bool SceneManager::hasVisiblePointCloud() const {
        return visiblePointCloudPointCount(scene_) != 0;
    }

    bool SceneManager::usesCombinedModelForRendering() const {
        return content_type_ == ContentType::SplatFiles ||
               (content_type_ == ContentType::Dataset && shouldUseCombinedModelForDataset());
    }

    bool SceneManager::hasVisibleSplatModelForRendering() const {
        std::lock_guard lock(state_mutex_);
        if (usesCombinedModelForRendering())
            return !scene_.getVisibleSplatNodeSlots().empty();
        return content_type_ == ContentType::Dataset &&
               hasRenderableGaussians(scene_.getTrainingModel()) &&
               scene_.isTrainingModelEffectivelyVisible();
    }

    const lfs::core::SplatData* SceneManager::getModelForRendering() const {
        std::lock_guard<std::mutex> lock(state_mutex_);

        switch (content_type_) {
        case ContentType::SplatFiles:
            return scene_.getCombinedModel();
        case ContentType::Dataset:
            return shouldUseCombinedModelForDataset() ? scene_.getCombinedModel() : scene_.getEffectiveTrainingModel();
        case ContentType::Empty:
            return scene_.hasNodes() ? scene_.getCombinedModel() : nullptr;
        }
        return nullptr;
    }

    void SceneManager::setModifierSelectionPreview(const core::Uuid& node_uuid,
                                                   std::optional<core::Tensor> selection) {
        {
            std::lock_guard lock(modifier_preview_mutex_);
            modifier_preview_node_ = node_uuid;
            modifier_preview_selection_ = std::move(selection);
            ++modifier_preview_generation_;
        }
        {
            std::lock_guard state_lock(state_mutex_);
            cached_render_state_.reset();
        }
        // The derived mask can change without a new payload (for example an
        // attribute-only graph or a Paint Selection stroke). Invalidating the
        // snapshot alone does not schedule a new scene render.
        if (auto* rendering = services().renderingOrNull())
            rendering->markDirty(DirtyFlag::SELECTION, FrameReason::Selection, "node_selection_preview");
    }

    SceneRenderState SceneManager::buildRenderState(const SceneRenderStateOptions options) const {
        modifier_manager_->tick();
        if (selection_service_) {
            selection_service_->pollPendingSelectionCounts();
        }
        core::Uuid modifier_preview_node;
        std::optional<core::Tensor> modifier_preview_selection;
        std::uint64_t modifier_preview_generation = 0;
        {
            std::lock_guard preview_lock(modifier_preview_mutex_);
            modifier_preview_node = modifier_preview_node_;
            modifier_preview_selection = modifier_preview_selection_;
            modifier_preview_generation = modifier_preview_generation_;
        }
        std::lock_guard<std::mutex> lock(state_mutex_);

        const auto scene_generation = app_store().scene_generation.get();
        const auto selection_generation = static_cast<std::uint64_t>(selection_.generation());
        const auto gaussian_selection_generation = scene_.selectionGeneration();
        const auto local_scene_generation = scene_.renderGeneration();
        const bool use_combined_model = usesCombinedModelForRendering();
        const auto temporal_camera_frame = scene_.temporalCameraFrame();
        const auto* current_model = options.metadata_only
                                        ? nullptr
                                        : (!use_combined_model
                                               ? (content_type_ == ContentType::Dataset ? scene_.getEffectiveTrainingModel()
                                                                                        : nullptr)
                                               : (options.current_geometry ? scene_.getCurrentCombinedModel()
                                                                           : scene_.getCombinedModel()));
        // Public PointCloud tensors can change without a Scene mutation. Keep
        // scanning nodes and refresh mutable ranges on every frame, while
        // immutable publisher ranges follow their generations. A mutable sparse
        // cloud must not force a CPU merge of an entire live dense reconstruction.
        // Camera and selection state stays fresh.
        const auto visible_point_cloud_nodes = collectVisiblePointCloudNodes(scene_);
        const auto point_cloud_nodes = collectPointCloudNodes(scene_);
        const auto node_active_sh_degrees = use_combined_model
                                                ? scene_.getVisibleNodeActiveShDegrees()
                                                : std::vector<int>{};
        const bool point_cloud_fallback = !options.metadata_only &&
                                          !hasRenderableGaussians(current_model) &&
                                          !visible_point_cloud_nodes.empty();
        const auto prepared_point_cloud = visible_point_cloud_nodes.size() > 1
                                              ? scene_.preparedPointCloudRender()
                                              : nullptr;
        std::shared_ptr<core::PointCloud> merged_point_cloud;
        if (point_cloud_fallback && point_cloud_nodes.size() > 1 && !prepared_point_cloud &&
            core::gpu_backend_available(core::default_gpu_backend())) {
            std::vector<MergedPointCloudCachePart> parts;
            parts.reserve(point_cloud_nodes.size());
            bool cacheable = true;
            size_t offset = 0;
            for (const auto* node : point_cloud_nodes) {
                const auto& source = node->evaluated_point_cloud ? node->evaluated_point_cloud : node->point_cloud;
                const auto& point_cloud = *source;
                const size_t point_count = static_cast<size_t>(point_cloud.size());
                if (!point_cloud.means.is_valid() || !point_cloud.colors.is_valid() ||
                    point_cloud.colors.shape().rank() == 0 ||
                    point_cloud.colors.shape()[0] < point_count) {
                    cacheable = false;
                    break;
                }
                MergedPointCloudCachePart part;
                part.node_uuid = node->uuid;
                part.source = source;
                part.means = point_cloud.means;
                part.colors = point_cloud.colors;
                part.revision = point_cloud.render_cache_revision;
                part.means_ptr = point_cloud.means.data_ptr();
                part.colors_ptr = point_cloud.colors.data_ptr();
                part.means_shape = point_cloud.means.shape();
                part.colors_shape = point_cloud.colors.shape();
                part.means_dtype = point_cloud.means.dtype();
                part.colors_dtype = point_cloud.colors.dtype();
                part.world_transform = scene_.getWorldTransform(node->id);
                part.offset = offset;
                part.count = static_cast<size_t>(point_cloud.size());
                part.visible = scene_.isNodeEffectivelyVisible(node->id);
                offset += part.count;
                parts.push_back(std::move(part));
            }
            if (cacheable) {
                const auto same_matrix = [](const glm::mat4& a, const glm::mat4& b) {
                    for (int column = 0; column < 4; ++column)
                        for (int row = 0; row < 4; ++row)
                            if (a[column][row] != b[column][row])
                                return false;
                    return true;
                };
                auto& cache = merged_point_cloud_cache_;
                const auto as_gpu_float = [](const core::Tensor& source) {
                    core::Tensor result = source.device() == core::Device::GPU ? source : source.gpu();
                    if (result.dtype() != core::DataType::Float32) {
                        result = result.to(core::DataType::Float32);
                    }
                    return result.contiguous();
                };
                const auto as_gpu_u8 = [](const core::Tensor& source) {
                    core::Tensor result = source.device() == core::Device::GPU ? source : source.gpu();
                    if (result.dtype() != core::DataType::UInt8) {
                        result = result.to(core::DataType::UInt8);
                    }
                    return result.contiguous();
                };
                const bool all_u8_colors = !parts.empty() && std::all_of(
                                                                 parts.begin(), parts.end(),
                                                                 [](const MergedPointCloudCachePart& part) {
                                                                     return part.colors_dtype == core::DataType::UInt8;
                                                                 });
                const core::DataType target_color_dtype =
                    all_u8_colors ? core::DataType::UInt8 : core::DataType::Float32;
                const size_t target_point_bytes =
                    3 * sizeof(float) +
                    (target_color_dtype == core::DataType::UInt8 ? 3 * sizeof(uint8_t) : 3 * sizeof(float));
                const auto source_identity_matches = [](const MergedPointCloudCachePart& old,
                                                        const MergedPointCloudCachePart& current) {
                    return old.node_uuid == current.node_uuid &&
                           old.means_dtype == current.means_dtype &&
                           old.colors_dtype == current.colors_dtype;
                };
                const auto copy_node = [&](core::Tensor& means_destination,
                                           core::Tensor& colors_destination,
                                           const MergedPointCloudCachePart& part,
                                           size_t source_begin,
                                           size_t destination_begin,
                                           size_t count) {
                    if (count == 0)
                        return;
                    const auto means = as_gpu_float(
                        part.source->means.slice(0, source_begin, source_begin + count));
                    means_destination.slice(0, destination_begin, destination_begin + count)
                        .copy_from(means);
                    const auto src_colors_slice =
                        part.source->colors.slice(0, source_begin, source_begin + count);
                    if (colors_destination.dtype() == core::DataType::UInt8 &&
                        part.source->colors.dtype() == core::DataType::UInt8) {
                        const auto colors = as_gpu_u8(src_colors_slice);
                        colors_destination.slice(0, destination_begin, destination_begin + count)
                            .copy_from(colors);
                    } else {
                        auto colors = as_gpu_float(src_colors_slice);
                        if (part.source->colors.dtype() == core::DataType::UInt8) {
                            colors = colors.mul(1.0f / 255.0f);
                        }
                        colors_destination.slice(0, destination_begin, destination_begin + count)
                            .copy_from(colors);
                    }
                };
                const auto ensure_merged_view = [&] {
                    if (!cache.merged) {
                        cache.merged = std::make_shared<core::PointCloud>();
                    }
                    if (cache.logical_points == 0) {
                        cache.merged->means = core::Tensor::zeros(
                            {size_t{0}, size_t{3}}, core::Device::GPU, core::DataType::Float32);
                        cache.merged->colors = core::Tensor::zeros(
                            {size_t{0}, size_t{3}}, core::Device::GPU,
                            cache.colors_storage.is_valid() ? cache.colors_storage.dtype() : core::DataType::Float32);
                    } else {
                        cache.merged->means = cache.means_storage.slice(0, 0, cache.logical_points);
                        cache.merged->colors = cache.colors_storage.slice(0, 0, cache.logical_points);
                    }
                    cache.merged->render_cache_revision = cache.revision;
                    cache.merged->attribute_names = scene_.effectivePointCloud(*point_cloud_nodes.front())->attribute_names;
                };
                const auto full_rebuild = [&](const bool deletion_rebuild) {
                    const auto merge_begin = std::chrono::steady_clock::now();
                    const size_t total = offset;
                    const size_t capacity = std::max<size_t>(total, 1);
                    cache.means_storage = core::Tensor::zeros_direct(
                        {capacity, size_t{3}}, capacity, core::Device::GPU, core::DataType::Float32);
                    cache.colors_storage = core::Tensor::zeros_direct(
                        {capacity, size_t{3}}, capacity, core::Device::GPU, target_color_dtype);
                    cache.transform_indices_storage = core::Tensor::zeros_direct(
                        {capacity}, capacity, core::Device::GPU, core::DataType::Int32);
                    for (size_t slot = 0; slot < parts.size(); ++slot) {
                        const auto& part = parts[slot];
                        copy_node(cache.means_storage, cache.colors_storage, part, 0, part.offset, part.count);
                        if (part.count > 0) {
                            cache.transform_indices_storage
                                .slice(0, part.offset, part.offset + part.count)
                                .fill_(static_cast<float>(slot));
                        }
                    }
                    cache.logical_points = total;
                    cache.data_capacity = capacity;
                    cache.parts = parts;
                    cache.transforms.clear();
                    cache.visibility.clear();
                    for (const auto& part : cache.parts) {
                        cache.transforms.push_back(part.world_transform);
                        cache.visibility.push_back(part.visible);
                    }
                    cache.transform_indices =
                        total == 0
                            ? std::make_shared<core::Tensor>(
                                  core::Tensor::zeros({size_t{0}}, core::Device::GPU, core::DataType::Int32))
                            : std::make_shared<core::Tensor>(
                                  cache.transform_indices_storage.slice(0, 0, total));
                    ++cache.revision;
                    cache.force_full_upload = true;
                    cache.dirty_ranges = total == 0
                                             ? std::vector<std::pair<size_t, size_t>>{}
                                             : std::vector<std::pair<size_t, size_t>>{{0, total}};
                    ensure_merged_view();
                    ++point_cloud_render_cache_stats_.merge_builds;
                    point_cloud_render_cache_stats_.merge_build_seconds +=
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - merge_begin).count();
                    const size_t bytes = total * target_point_bytes;
                    point_cloud_render_cache_stats_.device_bytes_moved += bytes;
                    if (deletion_rebuild) {
                        point_cloud_render_cache_stats_.deletion_rebuild_bytes += bytes;
                    }
                };

                bool rebuild = !cache.merged || !cache.transform_indices_storage.is_valid() ||
                               cache.colors_storage.dtype() != target_color_dtype ||
                               cache.parts.size() != parts.size();
                if (!rebuild) {
                    for (size_t i = 0; i < parts.size(); ++i) {
                        if (!source_identity_matches(cache.parts[i], parts[i])) {
                            rebuild = true;
                            break;
                        }
                    }
                }

                if (rebuild) {
                    const bool deletion_rebuild = cache.merged && cache.parts.size() != parts.size();
                    full_rebuild(deletion_rebuild);
                } else {
                    cache.dirty_ranges.clear();
                    cache.force_full_upload = false;
                    bool data_changed = false;
                    bool layout_changed = false;
                    size_t operation_bytes = 0;
                    const size_t prev_logical_points = cache.logical_points;
                    size_t layout_dirty_begin = cache.logical_points;
                    std::vector<bool> count_changed(parts.size(), false);
                    for (size_t i = 0; i < parts.size(); ++i)
                        parts[i].offset = cache.parts[i].offset;
                    for (size_t i = 0; i < parts.size(); ++i) {
                        auto& old = cache.parts[i];
                        auto& current = parts[i];
                        if (current.count == old.count)
                            continue;
                        count_changed[i] = true;
                        const auto old_count = old.count;
                        const auto old_logical_points = cache.logical_points;
                        const std::ptrdiff_t delta = static_cast<std::ptrdiff_t>(current.count) -
                                                     static_cast<std::ptrdiff_t>(old_count);
                        const size_t suffix_begin = old.offset + old_count;
                        const size_t suffix_count = old_logical_points - suffix_begin;
                        if (delta > 0 && old_logical_points + static_cast<size_t>(delta) > cache.data_capacity) {
                            const size_t new_logical_points = old_logical_points + static_cast<size_t>(delta);
                            const size_t capacity = std::max(new_logical_points,
                                                             std::max<size_t>(cache.data_capacity * 2, 1));
                            core::Tensor new_means = core::Tensor::zeros_direct(
                                {capacity, size_t{3}}, capacity, core::Device::GPU, core::DataType::Float32);
                            core::Tensor new_colors = core::Tensor::zeros_direct(
                                {capacity, size_t{3}}, capacity, core::Device::GPU, target_color_dtype);
                            core::Tensor new_indices = core::Tensor::zeros_direct(
                                {capacity}, capacity, core::Device::GPU, core::DataType::Int32);
                            for (const auto& old_part : cache.parts) {
                                if (old_part.count == 0)
                                    continue;
                                const size_t destination = old_part.offset >= suffix_begin
                                                               ? old_part.offset + static_cast<size_t>(delta)
                                                               : old_part.offset;
                                new_means.slice(0, destination, destination + old_part.count)
                                    .copy_from(cache.means_storage.slice(0, old_part.offset,
                                                                         old_part.offset + old_part.count));
                                new_colors.slice(0, destination, destination + old_part.count)
                                    .copy_from(cache.colors_storage.slice(0, old_part.offset,
                                                                          old_part.offset + old_part.count));
                                new_indices.slice(0, destination, destination + old_part.count)
                                    .copy_from(cache.transform_indices_storage.slice(0, old_part.offset,
                                                                                     old_part.offset + old_part.count));
                            }
                            cache.means_storage = std::move(new_means);
                            cache.colors_storage = std::move(new_colors);
                            cache.transform_indices_storage = std::move(new_indices);
                            cache.data_capacity = capacity;
                            cache.force_full_upload = true;
                            operation_bytes += old_logical_points * (target_point_bytes + sizeof(std::int32_t));
                        } else if (suffix_count > 0) {
                            const size_t destination = static_cast<size_t>(
                                static_cast<std::ptrdiff_t>(suffix_begin) + delta);
                            const auto means_suffix = cache.means_storage
                                                          .slice(0, suffix_begin, suffix_begin + suffix_count)
                                                          .clone();
                            const auto colors_suffix = cache.colors_storage
                                                           .slice(0, suffix_begin, suffix_begin + suffix_count)
                                                           .clone();
                            const auto indices_suffix = cache.transform_indices_storage
                                                            .slice(0, suffix_begin, suffix_begin + suffix_count)
                                                            .clone();
                            cache.means_storage.slice(0, destination, destination + suffix_count)
                                .copy_from(means_suffix);
                            cache.colors_storage.slice(0, destination, destination + suffix_count)
                                .copy_from(colors_suffix);
                            cache.transform_indices_storage.slice(0, destination, destination + suffix_count)
                                .copy_from(indices_suffix);
                            operation_bytes += suffix_count * (target_point_bytes + sizeof(std::int32_t));
                        }
                        size_t copy_begin = 0;
                        if (delta > 0 &&
                            old.means_ptr == current.means_ptr &&
                            old.colors_ptr == current.colors_ptr &&
                            old.means_dtype == current.means_dtype &&
                            old.colors_dtype == current.colors_dtype) {
                            if (const auto dirty_begin = current.source->dirtyBeginSince(old.revision)) {
                                copy_begin = std::min(*dirty_begin, old_count);
                            }
                        }
                        const size_t copy_count = current.count - copy_begin;
                        copy_node(cache.means_storage, cache.colors_storage, current,
                                  copy_begin, old.offset + copy_begin, copy_count);
                        operation_bytes += copy_count * target_point_bytes;
                        if (delta > 0) {
                            cache.transform_indices_storage
                                .slice(0, old.offset + old_count, old.offset + current.count)
                                .fill_(static_cast<float>(i));
                            operation_bytes += static_cast<size_t>(delta) * sizeof(std::int32_t);
                        }
                        cache.logical_points = static_cast<size_t>(
                            static_cast<std::ptrdiff_t>(old_logical_points) + delta);
                        old.count = current.count;
                        for (size_t j = i + 1; j < parts.size(); ++j) {
                            parts[j].offset = static_cast<size_t>(
                                static_cast<std::ptrdiff_t>(parts[j].offset) + delta);
                            cache.parts[j].offset = parts[j].offset;
                        }
                        layout_dirty_begin = std::min(layout_dirty_begin, old.offset + copy_begin);
                        data_changed = true;
                        layout_changed = true;
                    }

                    for (size_t i = 0; i < parts.size(); ++i) {
                        const auto& old = cache.parts[i];
                        const auto& current = parts[i];
                        const bool content_changed = current.revision == 0 ||
                                                     old.revision != current.revision ||
                                                     old.means_ptr != current.means_ptr ||
                                                     old.colors_ptr != current.colors_ptr ||
                                                     old.means_shape != current.means_shape ||
                                                     old.colors_shape != current.colors_shape ||
                                                     old.means_dtype != current.means_dtype ||
                                                     old.colors_dtype != current.colors_dtype;
                        if (content_changed && current.count > 0 && !count_changed[i]) {
                            size_t copy_begin = 0;
                            if (old.means_ptr == current.means_ptr &&
                                old.colors_ptr == current.colors_ptr &&
                                old.means_dtype == current.means_dtype &&
                                old.colors_dtype == current.colors_dtype) {
                                if (const auto dirty_begin = current.source->dirtyBeginSince(old.revision)) {
                                    copy_begin = std::min(*dirty_begin, current.count);
                                }
                            }
                            if (copy_begin < current.count) {
                                const size_t copy_count = current.count - copy_begin;
                                copy_node(cache.means_storage, cache.colors_storage, current,
                                          copy_begin, current.offset + copy_begin, copy_count);
                                cache.dirty_ranges.emplace_back(current.offset + copy_begin, copy_count);
                                operation_bytes += copy_count * target_point_bytes;
                                data_changed = true;
                            }
                        }
                    }

                    if (layout_changed && layout_dirty_begin < cache.logical_points) {
                        cache.dirty_ranges.emplace_back(layout_dirty_begin,
                                                        cache.logical_points - layout_dirty_begin);
                    }
                    std::sort(cache.dirty_ranges.begin(), cache.dirty_ranges.end());
                    size_t range_count = 0;
                    for (size_t i = 0; i < cache.dirty_ranges.size(); ++i) {
                        const auto range = cache.dirty_ranges[i];
                        if (range_count && range.first <= cache.dirty_ranges[range_count - 1].first +
                                                              cache.dirty_ranges[range_count - 1].second) {
                            auto& previous = cache.dirty_ranges[range_count - 1];
                            previous.second = std::max(previous.first + previous.second,
                                                       range.first + range.second) -
                                              previous.first;
                        } else {
                            cache.dirty_ranges[range_count++] = range;
                        }
                    }
                    cache.dirty_ranges.resize(range_count);
                    if (range_count == 1 && cache.dirty_ranges[0].first == 0 &&
                        cache.dirty_ranges[0].second >= cache.logical_points) {
                        cache.force_full_upload = true;
                    }

                    size_t pose_changes = 0;
                    size_t visibility_changes = 0;
                    cache.transforms.resize(parts.size());
                    cache.visibility.resize(parts.size());
                    for (size_t i = 0; i < parts.size(); ++i) {
                        if (!same_matrix(cache.parts[i].world_transform, parts[i].world_transform)) {
                            ++pose_changes;
                        }
                        if (cache.parts[i].visible != parts[i].visible) {
                            ++visibility_changes;
                        }
                        cache.transforms[i] = parts[i].world_transform;
                        cache.visibility[i] = parts[i].visible;
                    }
                    if (layout_changed) {
                        cache.transform_indices =
                            offset == 0
                                ? std::make_shared<core::Tensor>(
                                      core::Tensor::zeros({size_t{0}}, core::Device::GPU, core::DataType::Int32))
                                : std::make_shared<core::Tensor>(
                                      cache.transform_indices_storage.slice(0, 0, offset));
                        if (offset == prev_logical_points) {
                            // Equal-net-delta boundary shift between parts: force upload so Vulkan refreshes shifted indices.
                            cache.force_full_upload = true;
                        }
                    }
                    if (data_changed) {
                        ++cache.revision;
                        point_cloud_render_cache_stats_.append_device_bytes += operation_bytes;
                        point_cloud_render_cache_stats_.device_bytes_moved += operation_bytes;
                    }
                    if (pose_changes) {
                        point_cloud_render_cache_stats_.pose_device_bytes += pose_changes * sizeof(glm::mat4);
                        point_cloud_render_cache_stats_.device_bytes_moved += pose_changes * sizeof(glm::mat4);
                    }
                    if (visibility_changes) {
                        point_cloud_render_cache_stats_.visibility_device_bytes += visibility_changes * sizeof(std::uint32_t);
                        point_cloud_render_cache_stats_.device_bytes_moved += visibility_changes * sizeof(std::uint32_t);
                    }
                    cache.logical_points = offset;
                    cache.parts = parts;
                    ensure_merged_view();
                    if (!data_changed && !pose_changes && !visibility_changes) {
                        ++point_cloud_render_cache_stats_.cache_hits;
                    }
                }
                merged_point_cloud = merged_point_cloud_cache_.merged;
            } else {
                merged_point_cloud_cache_.reset();
            }
        } else {
            merged_point_cloud_cache_.reset();
        }
        // A single point cloud is referenced, not copied, so its state stays valid; only a merge owns a copy.
        const bool point_cloud_shared = point_cloud_fallback && point_cloud_nodes.size() == 1;
        if ((!point_cloud_fallback ||
             (point_cloud_shared && cached_render_state_ &&
              cached_render_state_->point_cloud == scene_.effectivePointCloud(*visible_point_cloud_nodes.front()))) &&
            cached_render_state_ &&
            cached_render_scene_generation_ == scene_generation &&
            cached_render_selection_generation_ == selection_generation &&
            cached_render_gaussian_selection_generation_ == gaussian_selection_generation &&
            cached_render_scene_generation_local_ == local_scene_generation &&
            cached_render_temporal_camera_frame_ == temporal_camera_frame &&
            cached_render_model_ == current_model &&
            cached_render_content_type_ == content_type_ &&
            cached_render_metadata_only_ == options.metadata_only &&
            cached_render_modifier_preview_generation_ == modifier_preview_generation &&
            cached_render_use_combined_ == use_combined_model &&
            cached_render_state_->node_active_sh_degrees == node_active_sh_degrees) {
            SceneRenderState cached = *cached_render_state_;
            if (cached.combined_model && !options.metadata_only && use_combined_model) {
                cached.owned_combined_model = scene_.sharePreparedCombinedModel();
                if (cached.owned_combined_model.get() != cached.combined_model)
                    cached.owned_combined_model.reset();
            }
            return cached;
        }

        SceneRenderState state;
        state.node_active_sh_degrees = node_active_sh_degrees;

        // Get combined model or point cloud. Comparison and GUI overlays pass
        // metadata_only so this snapshot cannot start a combined-model worker.
        bool hidden_dataset_training_model = false;
        if (!options.metadata_only && use_combined_model) {
            state.combined_model = current_model;
            if (current_model) {
                state.owned_combined_model = scene_.sharePreparedCombinedModel();
                if (state.owned_combined_model.get() != current_model)
                    state.owned_combined_model.reset();
            }
        } else if (!options.metadata_only && content_type_ == ContentType::Dataset) {
            state.combined_model = scene_.getEffectiveTrainingModel();
            hidden_dataset_training_model =
                state.combined_model != nullptr &&
                !scene_.isTrainingModelEffectivelyVisible();
        }

        // Fall back to the visible point cloud whenever the active splat model is absent or empty.
        // This keeps dataset "ready" scenes renderable before training has produced gaussians.
        if (!options.metadata_only && !hasRenderableGaussians(state.combined_model)) {
            if (point_cloud_nodes.size() > 1) {
                if (prepared_point_cloud) {
                    state.owned_point_cloud = prepared_point_cloud;
                } else {
                    state.owned_point_cloud = merged_point_cloud
                                                  ? std::move(merged_point_cloud)
                                                  : buildMergedVisiblePointCloud(scene_, visible_point_cloud_nodes);
                }
                state.point_cloud = state.owned_point_cloud.get();
                state.point_cloud_transform =
                    rendering::dataWorldTransformToVisualizerWorld(glm::mat4(1.0f));
                if (!merged_point_cloud_cache_.transforms.empty() && state.owned_point_cloud == merged_point_cloud_cache_.merged) {
                    state.point_cloud_model_transforms.reserve(merged_point_cloud_cache_.transforms.size());
                    for (const auto& transform : merged_point_cloud_cache_.transforms) {
                        state.point_cloud_model_transforms.push_back(
                            rendering::dataWorldTransformToVisualizerWorld(transform));
                    }
                    state.point_cloud_transform_indices = merged_point_cloud_cache_.transform_indices;
                    state.point_cloud_visibility_mask = merged_point_cloud_cache_.visibility;
                    state.point_cloud_dirty_ranges = merged_point_cloud_cache_.dirty_ranges;
                    state.point_cloud_revision = merged_point_cloud_cache_.revision;
                    state.point_cloud_force_full_upload = merged_point_cloud_cache_.force_full_upload;
                }
            } else if (visible_point_cloud_nodes.size() == 1) {
                const auto* node = visible_point_cloud_nodes.front();
                state.owned_point_cloud = node->evaluated_point_cloud ? node->evaluated_point_cloud : node->point_cloud;
                state.point_cloud = state.owned_point_cloud.get();
                state.point_cloud_transform = rendering::dataWorldTransformToVisualizerWorld(
                    scene_.getWorldTransform(visible_point_cloud_nodes.front()->id));
            }
        }

        state.meshes = scene_.getVisibleMeshes(true);
        for (auto& vm : state.meshes) {
            vm.transform = rendering::dataWorldTransformToVisualizerWorld(vm.transform);
            vm.is_selected = selection_.isNodeSelected(vm.node_id);
        }

        // Get transforms and indices. A hidden dataset training model may still
        // be owned by the trainer; cull it through the render-state node mask
        // instead of letting the model pointer disappear.
        if (hidden_dataset_training_model) {
            const auto* const training_node = scene_.getNodeByUuid(scene_.getTrainingModelNodeUuid());
            const glm::mat4 transform = training_node
                                            ? scene_.getWorldTransform(training_node->id)
                                            : glm::mat4(1.0f);
            state.model_transforms = {
                rendering::dataWorldTransformToVisualizerWorld(transform)};
            state.transform_indices.reset();
            state.visible_splat_count = 0;
            state.node_visibility_mask = {false};
        } else {
            state.model_transforms = scene_.getVisibleNodeTransforms();
            for (auto& transform : state.model_transforms) {
                transform = rendering::dataWorldTransformToVisualizerWorld(transform);
            }
            if (!options.metadata_only && state.model_transforms.size() > 1) {
                state.transform_indices = scene_.getTransformIndices();
            }

            // Get node visibility mask (for consolidated models)
            state.node_visibility_mask = scene_.getNodeVisibilityMask();
            state.visible_splat_count = state.node_visibility_mask.empty()
                                            ? state.model_transforms.size()
                                            : static_cast<size_t>(std::count(
                                                  state.node_visibility_mask.begin(),
                                                  state.node_visibility_mask.end(),
                                                  true));
        }
        state.camera_scene_transforms = scene_.getVisibleCameraSceneTransforms();
        for (auto& transform : state.camera_scene_transforms) {
            transform = rendering::dataWorldTransformToVisualizerWorld(transform);
        }

        // Bind learned skybox orientation to the owning training/checkpoint node, not model_transforms.front().
        {
            std::optional<glm::mat4> owner_world;
            if (const auto* const training_node = scene_.getNodeByUuid(scene_.getTrainingModelNodeUuid())) {
                owner_world = scene_.getWorldTransform(training_node->id);
            } else if (const auto visible_slots = scene_.getVisibleSplatNodeSlots();
                       visible_slots.size() == 1 && visible_slots.front().node) {
                owner_world = scene_.getWorldTransform(visible_slots.front().node->id);
            }
            if (owner_world) {
                const glm::mat4 vis_transform = rendering::dataWorldTransformToVisualizerWorld(*owner_world);
                state.skybox_world_to_data =
                    glm::transpose(rendering::orthonormalizedRotation(vis_transform));
            } else {
                state.skybox_world_to_data = rendering::DATA_TO_VISUALIZER_WORLD_AXES;
            }
        }

        // Renderers consume masks in visible-model order. Scene selection state remains full-scene
        // so hidden-node selections survive visibility toggles. metadata_only must not
        // gather the combined-visible selection tensor.
        if (!options.metadata_only && !hidden_dataset_training_model) {
            state.selection_mask = scene_.getVisibleSelectionMask();
            if (modifier_preview_selection && modifier_preview_selection->is_valid()) {
                std::vector<core::Tensor> masks;
                for (const auto* visible_node : scene_.getVisibleNodes()) {
                    const auto* model = scene_.effectiveModel(*visible_node);
                    if (!model)
                        continue;
                    if (visible_node->uuid == modifier_preview_node &&
                        modifier_preview_selection->numel() == static_cast<size_t>(model->size()))
                        masks.push_back(modifier_preview_selection->to(core::DataType::Bool));
                    else
                        masks.push_back(core::Tensor::zeros_bool(
                            {static_cast<size_t>(model->size())},
                            modifier_preview_selection->device()));
                }
                if (!masks.empty())
                    state.selection_mask =
                        std::make_shared<core::Tensor>(core::Tensor::cat(masks, 0));
            }
        }
        const size_t render_splat_count = state.combined_model
                                              ? static_cast<size_t>(state.combined_model->size())
                                              : scene_.getTotalGaussianCount();
        if (state.selection_mask && state.selection_mask->is_valid() &&
            state.selection_mask->numel() != render_splat_count) {
            state.selection_mask.reset();
        }
        // Authoritative non-empty selection (Scene::has_selection_ / hasSelection()).
        // Mask pointer validity alone is not enough: a size-matched all-zero tensor
        // must not report has_selection (see uploadOverlayBindings gate).
        state.has_selection = (modifier_preview_selection.has_value() || scene_.hasSelection()) &&
                              (options.metadata_only ||
                               (state.selection_mask && state.selection_mask->is_valid()));

        // Get cropboxes (before lock — no selection dependency)
        state.cropboxes = scene_.getRenderableCropBoxes();
        for (auto& cropbox : state.cropboxes) {
            cropbox.world_transform = rendering::dataWorldTransformToVisualizerWorld(cropbox.world_transform);
        }
        state.ellipsoids = scene_.getRenderableEllipsoids();
        for (auto& ellipsoid : state.ellipsoids) {
            ellipsoid.world_transform = rendering::dataWorldTransformToVisualizerWorld(ellipsoid.world_transform);
        }
        state.crop_polygons = scene_.getRenderableCropPolygons();
        for (auto& polygon : state.crop_polygons) {
            polygon.world_transform = rendering::dataWorldTransformToVisualizerWorld(polygon.world_transform);
        }

        // Read selection-dependent state
        {
            std::shared_lock slock(selection_.mutex());
            const auto& sel_ids = selection_.selectedNodeIds();
            if (!sel_ids.empty()) {
                const auto* first = scene_.getNodeById(*sel_ids.begin());
                state.selected_node_name = first ? first->name : "";

                if (first) {
                    core::NodeId cropbox_id = core::NULL_NODE;
                    if (first->type == core::NodeType::CROPBOX) {
                        cropbox_id = first->id;
                    } else if (first->type == core::NodeType::SPLAT || first->type == core::NodeType::POINTCLOUD) {
                        cropbox_id = scene_.getCropBoxForSplat(first->id);
                    }
                    if (cropbox_id != core::NULL_NODE) {
                        for (size_t i = 0; i < state.cropboxes.size(); ++i) {
                            if (state.cropboxes[i].node_id == cropbox_id) {
                                state.selected_cropbox_index = static_cast<int>(i);
                                break;
                            }
                        }
                    }
                }
            }
        }
        // getNodeMask() may promote shared→exclusive internally, call outside shared_lock
        state.selected_node_mask = selection_.getNodeMask(scene_);

        // The cache must not pin the aggregate: discarding it before an import frees its
        // memory. Only the returned snapshot owns it.
        auto owned_combined_model = std::move(state.owned_combined_model);
        cached_render_state_ = std::make_shared<const SceneRenderState>(std::move(state));
        cached_render_scene_generation_ = scene_generation;
        cached_render_selection_generation_ = selection_generation;
        cached_render_gaussian_selection_generation_ = gaussian_selection_generation;
        cached_render_scene_generation_local_ = local_scene_generation;
        cached_render_temporal_camera_frame_ = temporal_camera_frame;
        cached_render_model_ = current_model;
        cached_render_content_type_ = content_type_;
        cached_render_metadata_only_ = options.metadata_only;
        cached_render_modifier_preview_generation_ = modifier_preview_generation;
        cached_render_use_combined_ = use_combined_model;
        SceneRenderState result = *cached_render_state_;
        result.owned_combined_model = std::move(owned_combined_model);
        return result;
    }

    SceneManager::PointCloudRenderCacheStats SceneManager::pointCloudRenderCacheStats() const {
        std::lock_guard<std::mutex> lock(state_mutex_);
        return point_cloud_render_cache_stats_;
    }

    void SceneManager::completePendingSelectionCounts() const {
        if (selection_service_) {
            selection_service_->completePendingSelectionCounts();
        }
    }

    SceneManager::SceneInfo SceneManager::getSceneInfo() const {
        std::lock_guard<std::mutex> lock(state_mutex_);

        SceneInfo info;

        switch (content_type_) {
        case ContentType::Empty:
            info.source_type = "Empty";
            break;

        case ContentType::SplatFiles:
            info.has_model = scene_.hasNodes();
            info.num_gaussians = scene_.getVisibleGaussianCount();
            info.num_nodes = scene_.getNodeCount();
            info.source_type = "Splat";
            if (!splat_paths_.empty()) {
                // splat_paths_ is unordered; node ids grow as nodes are added, so the
                // highest id is the most recently added node.
                auto newest = splat_paths_.begin();
                core::NodeId newest_id = scene_.getNodeIdByUuid(newest->first);
                for (auto it = std::next(newest); it != splat_paths_.end(); ++it) {
                    if (const core::NodeId id = scene_.getNodeIdByUuid(it->first); id > newest_id) {
                        newest = it;
                        newest_id = id;
                    }
                }
                info.source_path = newest->second;
                // Determine specific type from extension
                auto ext = lfs::core::path_to_utf8(info.source_path.extension());
                std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
                if (lfs::io::is_ssog_path(info.source_path)) {
                    info.source_type = "SSOG";
                } else if (lfs::io::is_lcc2_path(info.source_path)) {
                    info.source_type = "LCC2";
                } else if (ext == ".sog") {
                    info.source_type = "SOG";
                } else if (ext == ".ply") {
                    info.source_type = "PLY";
                } else if (ext == ".spz") {
                    info.source_type = "SPZ";
                } else if (ext == ".glb") {
                    info.source_type = "GLB";
                } else if (ext == ".rad") {
                    info.source_type = "RAD";
                }
            }
            break;

        case ContentType::Dataset:
            // For dataset mode, get info from scene directly (Scene owns the model)
            info.has_model = scene_.hasNodes();
            if (info.has_model) {
                info.num_gaussians = shouldUseCombinedModelForDataset()
                                         ? scene_.getVisibleGaussianCount()
                                         : scene_.getTrainingModelGaussianCount();
            }
            info.num_nodes = scene_.getNodeCount();
            info.source_type = "Dataset";
            info.source_path = dataset_path_;
            break;
        }

        LOG_TRACE("Scene info - type: {}, gaussians: {}, nodes: {}",
                  info.source_type, info.num_gaussians, info.num_nodes);

        return info;
    }

    void SceneManager::syncCropToolRenderSettings(const core::SceneNode* node) {
        if (!node)
            return;
        auto* rm = services().renderingOrNull();
        if (!rm)
            return;

        auto settings = rm->getSettings();
        if (node->type == core::NodeType::CROPBOX && !settings.show_crop_box) {
            settings.show_crop_box = true;
            rm->updateSettings(settings);
        } else if (node->type == core::NodeType::ELLIPSOID && !settings.show_ellipsoid) {
            settings.show_ellipsoid = true;
            rm->updateSettings(settings);
        }
    }

    bool SceneManager::canApplyCropToNode(const core::NodeId id) const {
        const auto* node = scene_.getNodeById(id);
        if (node && node->type == core::NodeType::SPLAT && scene_.isNodeEffectivelyLocked(id)) {
            LOG_WARN("Cannot crop '{}': node is locked", node->name);
            return false;
        }
        return true;
    }

    void SceneManager::handleCropActivePly(const lfs::geometry::BoundingBox& crop_box, const bool inverse, const core::NodeId target_node_id) {
        if (rejectsRoiCrop(scene_, target_node_id))
            return;
        std::vector<std::string> splat_node_names;
        std::vector<std::string> pointcloud_node_names;
        bool had_selection = false;

        const auto add_crop_target = [&](const core::NodeId node_id) {
            const auto* selected = scene_.getNodeById(node_id);
            if (!selected)
                return;

            if (selected->type == core::NodeType::CROPBOX || selected->type == core::NodeType::ELLIPSOID ||
                selected->type == core::NodeType::CROP_POLYGON) {
                selected = scene_.getNodeById(selected->parent_id);
                if (!selected)
                    return;
            }

            if (selected->type == core::NodeType::SPLAT && selected->model_streamed) {
                LOG_WARN("'{}' is a streamed model and cannot be edited.", selected->name);
            } else if (selected->type == core::NodeType::SPLAT) {
                splat_node_names.push_back(selected->name);
            } else if (selected->type == core::NodeType::POINTCLOUD) {
                pointcloud_node_names.push_back(selected->name);
            }
        };

        if (target_node_id != core::NULL_NODE) {
            had_selection = true;
            add_crop_target(target_node_id);
        } else {
            std::shared_lock slock(selection_.mutex());
            const auto& sel_ids = selection_.selectedNodeIds();
            if (!sel_ids.empty()) {
                had_selection = true;
                for (const core::NodeId nid : sel_ids) {
                    add_crop_target(nid);
                }
            }
        }
        // Fall back to visible nodes if no selection
        if (splat_node_names.empty() && pointcloud_node_names.empty() && !had_selection) {
            for (const auto* node : scene_.getVisibleNodes()) {
                if (node->type == core::NodeType::SPLAT && !node->model_streamed) {
                    splat_node_names.push_back(node->name);
                } else if (node->type == core::NodeType::POINTCLOUD) {
                    pointcloud_node_names.push_back(node->name);
                }
            }
        }

        for (const auto& name : splat_node_names) {
            if (!canApplyCropToNode(scene_.getNodeIdByName(name)))
                return;
        }

        const auto crop_box_for_node = [this, &crop_box](const core::NodeId node_id) {
            lfs::geometry::BoundingBox local_crop_box = crop_box;
            const glm::mat4 node_world_transform = scene_coords::nodeDataWorldTransform(scene_, node_id);
            if (crop_box.hasFullTransform()) {
                local_crop_box.setworld2BBox(crop_box.getworld2BBoxMat4() * node_world_transform);
            } else {
                const lfs::geometry::EuclideanTransform node_to_world(node_world_transform);
                local_crop_box.setworld2BBox(crop_box.getworld2BBox() * node_to_world);
            }
            return local_crop_box;
        };

        const auto disable_crop_box_for_node = [this, target_node_id](const core::NodeId node_id) {
            const auto* source = scene_.getNodeById(target_node_id);
            core::NodeId cropbox_id = source && source->type == core::NodeType::CROPBOX && source->parent_id == node_id
                                          ? source->id
                                          : scene_.getCropForRole(node_id, core::CropRole::Secondary, core::NodeType::CROPBOX);
            if (cropbox_id == core::NULL_NODE && (!source || source->type != core::NodeType::CROPBOX))
                cropbox_id = scene_.getCropBoxForSplat(node_id);
            if (cropbox_id == core::NULL_NODE)
                return;

            const auto* cropbox_node = scene_.getNodeById(cropbox_id);
            if (!cropbox_node)
                return;

            auto* mutable_cropbox = scene_.getMutableNode(cropbox_node->name);
            if (mutable_cropbox && mutable_cropbox->cropbox)
                mutable_cropbox->cropbox->enabled = false;
        };

        // Crop point cloud data (GPU-accelerated)
        for (const auto& node_name : pointcloud_node_names) {
            auto* node = scene_.getMutableNode(node_name);
            if (!node || !node->point_cloud)
                continue;

            const lfs::geometry::BoundingBox local_crop_box = crop_box_for_node(node->id);

            const glm::mat4 m = local_crop_box.hasFullTransform()
                                    ? local_crop_box.getworld2BBoxMat4()
                                    : local_crop_box.getworld2BBox().toMat4();
            const glm::vec3 bounds_min = local_crop_box.getMinBounds();
            const glm::vec3 bounds_max = local_crop_box.getMaxBounds();
            const auto& means = node->point_cloud->means;
            const auto& colors = node->point_cloud->colors;
            const size_t num_points = node->point_cloud->size();
            const auto device = means.device();

            // GLM column-major -> row-major for tensor matmul
            const auto transform = lfs::core::Tensor::from_vector({m[0][0], m[1][0], m[2][0], m[3][0],
                                                                   m[0][1], m[1][1], m[2][1], m[3][1],
                                                                   m[0][2], m[1][2], m[2][2], m[3][2],
                                                                   m[0][3], m[1][3], m[2][3], m[3][3]},
                                                                  {4, 4}, device);

            // Transform and filter on GPU
            const auto ones = lfs::core::Tensor::ones({num_points, 1}, device);
            const auto local_pos = transform.mm(means.cat(ones, 1).t()).t();

            const auto x = local_pos.slice(1, 0, 1).squeeze(1);
            const auto y = local_pos.slice(1, 1, 2).squeeze(1);
            const auto z = local_pos.slice(1, 2, 3).squeeze(1);

            auto mask = (x >= bounds_min.x) && (x <= bounds_max.x) &&
                        (y >= bounds_min.y) && (y <= bounds_max.y) &&
                        (z >= bounds_min.z) && (z <= bounds_max.z);
            if (inverse)
                mask = mask.logical_not();

            const auto indices = mask.nonzero().squeeze(1);
            const size_t filtered_count = indices.size(0);

            if (filtered_count > 0 && filtered_count < num_points) {
                const op::SceneGraphCaptureOptions history_options{
                    .mode = op::SceneGraphCaptureMode::FULL,
                    .include_selected_nodes = false,
                    .include_scene_context = false,
                };
                auto history_before = op::SceneGraphPatchEntry::captureState(*this, {node_name}, history_options);
                const uint64_t prev_rev = node->point_cloud->render_cache_revision;
                auto cropped_pc = std::make_shared<lfs::core::PointCloud>(
                    means.index_select(0, indices), colors.index_select(0, indices));
                cropped_pc->render_cache_revision = prev_rev != 0 ? prev_rev + 1 : 1;
                node->point_cloud = std::move(cropped_pc);
                node->gaussian_count.store(filtered_count, std::memory_order_release);
                scene_.markPayloadDiverged(node->id);

                LOG_INFO("Cropped PointCloud '{}': {} -> {} points", node_name, num_points, filtered_count);

                disable_crop_box_for_node(node->id);
                op::undoHistory().push(std::make_unique<op::SceneGraphPatchEntry>(
                    *this, "Crop Box", std::move(history_before),
                    op::SceneGraphPatchEntry::captureState(*this, {node_name}, history_options)));
            }
        }

        if (splat_node_names.empty()) {
            if (!pointcloud_node_names.empty()) {
                scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
                if (services().renderingOrNull()) {
                    services().renderingOrNull()->markDirty(DirtyFlag::SPLATS, lfs::vis::FrameReason::SceneChange);
                }
            }
            return;
        }

        // Only change content type when cropping SPLAT nodes
        changeContentType(ContentType::SplatFiles);

        // Capture scene state for undo/redo before modifying splat data
        std::vector<core::NodeId> crop_targets;
        crop_targets.reserve(splat_node_names.size());
        for (const auto& name : splat_node_names)
            crop_targets.push_back(scene_.getNodeIdByName(name));
        SplatCropHistory history(*this, "Crop Box", std::move(crop_targets));
        bool changed = false;

        for (const auto& node_name : splat_node_names) {
            auto* node = scene_.getMutableNode(node_name);
            if (!node || !node->model) {
                continue;
            }

            try {
                const size_t original_visible = node->model->visible_count();

                const lfs::geometry::BoundingBox local_crop_box = crop_box_for_node(node->id);

                const auto applied_mask = lfs::core::soft_crop_by_cropbox(*node->model, local_crop_box, inverse);
                if (!applied_mask.is_valid()) {
                    continue;
                }

                const size_t new_visible = node->model->visible_count();
                if (new_visible == original_visible) {
                    continue;
                }
                scene_.markPayloadDiverged(node->id);
                changed = true;

                LOG_INFO("Cropped '{}': {} -> {} visible", node_name, original_visible, new_visible);

                state::PLYAdded{
                    .name = node_name,
                    .uuid = node->uuid,
                    .node_gaussians = new_visible,
                    .total_gaussians = scene_.getTotalGaussianCount(),
                    .is_visible = true,
                    .parent_name = "",
                    .is_group = false,
                    .node_type = 0 // SPLAT
                }
                    .emit();

            } catch (const std::exception& e) {
                LOG_ERROR("Failed to crop '{}': {}", node_name, e.what());
            }
        }

        history.finish(changed);

        scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
    }

    void SceneManager::handleCropByEllipsoid(const glm::mat4& world_transform, const glm::vec3& radii, const bool inverse, const core::NodeId target_node_id) {
        if (rejectsRoiCrop(scene_, target_node_id))
            return;
        std::vector<std::string> splat_node_names;
        std::vector<std::string> pointcloud_node_names;
        bool had_selection = false;

        const auto add_crop_target = [&](const core::NodeId node_id) {
            const auto* selected = scene_.getNodeById(node_id);
            if (!selected)
                return;

            if (selected->type == core::NodeType::CROPBOX || selected->type == core::NodeType::ELLIPSOID ||
                selected->type == core::NodeType::CROP_POLYGON) {
                selected = scene_.getNodeById(selected->parent_id);
                if (!selected)
                    return;
            }

            if (selected->type == core::NodeType::SPLAT && selected->model_streamed) {
                LOG_WARN("'{}' is a streamed model and cannot be edited.", selected->name);
            } else if (selected->type == core::NodeType::SPLAT) {
                splat_node_names.push_back(selected->name);
            } else if (selected->type == core::NodeType::POINTCLOUD) {
                pointcloud_node_names.push_back(selected->name);
            }
        };

        if (target_node_id != core::NULL_NODE) {
            had_selection = true;
            add_crop_target(target_node_id);
        } else {
            std::shared_lock slock(selection_.mutex());
            const auto& sel_ids = selection_.selectedNodeIds();
            if (!sel_ids.empty()) {
                had_selection = true;
                for (const core::NodeId nid : sel_ids) {
                    add_crop_target(nid);
                }
            }
        }
        if (splat_node_names.empty() && pointcloud_node_names.empty() && !had_selection) {
            for (const auto* node : scene_.getVisibleNodes()) {
                if (node->type == core::NodeType::SPLAT && !node->model_streamed) {
                    splat_node_names.push_back(node->name);
                } else if (node->type == core::NodeType::POINTCLOUD) {
                    pointcloud_node_names.push_back(node->name);
                }
            }
        }

        for (const auto& name : splat_node_names) {
            if (!canApplyCropToNode(scene_.getNodeIdByName(name)))
                return;
        }

        const glm::mat4 inv_world = glm::inverse(world_transform);

        // Crop point clouds
        for (const auto& node_name : pointcloud_node_names) {
            auto* node = scene_.getMutableNode(node_name);
            if (!node || !node->point_cloud)
                continue;

            const auto& means = node->point_cloud->means;
            const auto& colors = node->point_cloud->colors;
            const size_t num_points = node->point_cloud->size();
            const auto device = means.device();

            // Compose with node's world transform
            const glm::mat4 node_world_transform = scene_coords::nodeDataWorldTransform(scene_, node->id);
            const glm::mat4 combined_transform = inv_world * node_world_transform;

            // Transform to ellipsoid local space
            const auto transform = lfs::core::Tensor::from_vector(
                {combined_transform[0][0], combined_transform[1][0], combined_transform[2][0], combined_transform[3][0],
                 combined_transform[0][1], combined_transform[1][1], combined_transform[2][1], combined_transform[3][1],
                 combined_transform[0][2], combined_transform[1][2], combined_transform[2][2], combined_transform[3][2],
                 combined_transform[0][3], combined_transform[1][3], combined_transform[2][3], combined_transform[3][3]},
                {4, 4}, device);

            const auto ones = lfs::core::Tensor::ones({num_points, 1}, device);
            const auto local_pos = transform.mm(means.cat(ones, 1).t()).t();

            const auto x = local_pos.slice(1, 0, 1).squeeze(1) / radii.x;
            const auto y = local_pos.slice(1, 1, 2).squeeze(1) / radii.y;
            const auto z = local_pos.slice(1, 2, 3).squeeze(1) / radii.z;

            auto mask = (x * x + y * y + z * z) <= 1.0f;
            if (inverse)
                mask = mask.logical_not();

            const auto indices = mask.nonzero().squeeze(1);
            const size_t filtered_count = indices.size(0);

            if (filtered_count > 0 && filtered_count < num_points) {
                const op::SceneGraphCaptureOptions history_options{
                    .mode = op::SceneGraphCaptureMode::FULL,
                    .include_selected_nodes = false,
                    .include_scene_context = false,
                };
                auto history_before = op::SceneGraphPatchEntry::captureState(*this, {node_name}, history_options);
                const uint64_t prev_rev = node->point_cloud->render_cache_revision;
                auto cropped_pc = std::make_shared<lfs::core::PointCloud>(
                    means.index_select(0, indices), colors.index_select(0, indices));
                cropped_pc->render_cache_revision = prev_rev != 0 ? prev_rev + 1 : 1;
                node->point_cloud = std::move(cropped_pc);
                node->gaussian_count.store(filtered_count, std::memory_order_release);
                scene_.markPayloadDiverged(node->id);
                LOG_INFO("Ellipsoid cropped PointCloud '{}': {} -> {} points", node_name, num_points, filtered_count);
                op::undoHistory().push(std::make_unique<op::SceneGraphPatchEntry>(
                    *this, "Crop Ellipsoid", std::move(history_before),
                    op::SceneGraphPatchEntry::captureState(*this, {node_name}, history_options)));
            }
        }

        if (splat_node_names.empty()) {
            if (!pointcloud_node_names.empty()) {
                scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
                if (services().renderingOrNull()) {
                    services().renderingOrNull()->markDirty(DirtyFlag::SPLATS, lfs::vis::FrameReason::SceneChange);
                }
            }
            return;
        }

        changeContentType(ContentType::SplatFiles);

        // Capture scene state for undo/redo before modifying splat data
        std::vector<core::NodeId> crop_targets;
        crop_targets.reserve(splat_node_names.size());
        for (const auto& name : splat_node_names)
            crop_targets.push_back(scene_.getNodeIdByName(name));
        SplatCropHistory history(*this, "Crop Ellipsoid", std::move(crop_targets));
        bool changed = false;

        for (const auto& node_name : splat_node_names) {
            auto* node = scene_.getMutableNode(node_name);
            if (!node || !node->model)
                continue;

            try {
                const size_t original_visible = node->model->visible_count();

                // Transform means to ellipsoid local space and apply mask
                const glm::mat4 node_world_transform = scene_coords::nodeDataWorldTransform(scene_, node->id);
                const glm::mat4 combined_transform = inv_world * node_world_transform;

                const auto applied_mask = lfs::core::soft_crop_by_ellipsoid(*node->model, combined_transform, radii, inverse);
                if (!applied_mask.is_valid())
                    continue;

                const size_t new_visible = node->model->visible_count();
                LOG_INFO("Ellipsoid cropped '{}': {} -> {} visible", node_name, original_visible, new_visible);
                if (new_visible == original_visible)
                    continue;
                scene_.markPayloadDiverged(node->id);
                changed = true;

                state::PLYAdded{
                    .name = node_name,
                    .uuid = node->uuid,
                    .node_gaussians = new_visible,
                    .total_gaussians = scene_.getTotalGaussianCount(),
                    .is_visible = true,
                    .parent_name = "",
                    .is_group = false,
                    .node_type = static_cast<int>(core::NodeType::SPLAT)}
                    .emit();

            } catch (const std::exception& e) {
                LOG_ERROR("Failed to ellipsoid crop '{}': {}", node_name, e.what());
            }
        }

        history.finish(changed);

        scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
    }

    void SceneManager::handleCropByPolygon(const glm::mat4& world_transform,
                                           const core::CropPolygonData& polygon,
                                           const core::NodeId target_node_id) {
        if (rejectsRoiCrop(scene_, target_node_id))
            return;
        const auto* target = scene_.getNodeById(target_node_id);
        const core::NodeId source_volume_id = target && target->type == core::NodeType::CROP_POLYGON
                                                  ? target->id
                                                  : core::NULL_NODE;
        if (source_volume_id != core::NULL_NODE)
            target = scene_.getNodeById(target->parent_id);
        if (target && target->type == core::NodeType::POINTCLOUD) {
            cropPointCloudByPolygon(target->id, world_transform, polygon, source_volume_id);
            return;
        }
        if (target && target->type == core::NodeType::SPLAT && target->model_streamed) {
            LOG_WARN("'{}' is a streamed model and cannot be edited.", target->name);
            return;
        }
        if (!target || target->type != core::NodeType::SPLAT || !target->model)
            return;
        if (!canApplyCropToNode(target->id))
            return;

        const std::string node_name = target->name;
        changeContentType(ContentType::SplatFiles);

        SplatCropHistory history(*this, "Crop Polygon", {target->id});
        bool changed = false;

        auto* node = scene_.getMutableNode(node_name);
        try {
            const size_t original_visible = node->model->visible_count();
            const glm::mat4 world_to_local =
                glm::inverse(world_transform) * scene_coords::nodeDataWorldTransform(scene_, node->id);
            const auto applied_mask = lfs::core::soft_crop_by_polygon(*node->model, world_to_local, polygon);
            const size_t new_visible = node->model->visible_count();
            LOG_INFO("Polygon cropped '{}': {} -> {} visible", node_name, original_visible, new_visible);
            if (applied_mask.is_valid() && new_visible != original_visible) {
                scene_.markPayloadDiverged(node->id);
                changed = true;
                state::PLYAdded{
                    .name = node_name,
                    .uuid = node->uuid,
                    .node_gaussians = new_visible,
                    .total_gaussians = scene_.getTotalGaussianCount(),
                    .is_visible = true,
                    .parent_name = "",
                    .is_group = false,
                    .node_type = static_cast<int>(core::NodeType::SPLAT)}
                    .emit();
            }
        } catch (const std::exception& e) {
            LOG_ERROR("Failed to polygon crop '{}': {}", node_name, e.what());
        }

        history.finish(changed);

        scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
    }

    void SceneManager::cropPointCloudByPolygon(const core::NodeId node_id,
                                               const glm::mat4& world_transform,
                                               const core::CropPolygonData& polygon, const core::NodeId source_volume_id) {
        const auto* target = scene_.getNodeById(node_id);
        if (!target || !target->point_cloud || target->point_cloud->size() == 0 ||
            !core::crop_polygon::isValidOutline(polygon.vertices) ||
            !core::crop_polygon::isValidHalfDepth(polygon.half_depth))
            return;

        // A hard filter like the box and ellipsoid crops of point clouds. One history entry
        // restores the points and the polygon the crop disables.
        const std::string node_name = target->name;
        const op::SceneGraphCaptureOptions history_options{
            .mode = op::SceneGraphCaptureMode::FULL,
            .include_selected_nodes = false,
            .include_scene_context = false,
        };
        auto history_before = op::SceneGraphPatchEntry::captureState(*this, {node_name}, history_options);

        auto* node = scene_.getMutableNode(node_name);
        const auto& means = node->point_cloud->means;
        const size_t num_points = node->point_cloud->size();
        const glm::mat4 points_to_polygon =
            glm::inverse(world_transform) * scene_coords::nodeDataWorldTransform(scene_, node->id);
        auto mask = lfs::core::compute_crop_polygon_mask(means, polygon.vertices, polygon.half_depth, points_to_polygon);
        if (polygon.inverse)
            mask = mask.logical_not();
        const auto indices = mask.nonzero().squeeze(1);
        const size_t filtered_count = indices.size(0);
        if (filtered_count == 0 || filtered_count == num_points)
            return;

        const uint64_t prev_rev = node->point_cloud->render_cache_revision;
        auto cropped_pc = std::make_shared<lfs::core::PointCloud>(
            means.index_select(0, indices), node->point_cloud->colors.index_select(0, indices));
        cropped_pc->render_cache_revision = prev_rev != 0 ? prev_rev + 1 : 1;
        node->point_cloud = std::move(cropped_pc);
        node->gaussian_count.store(filtered_count, std::memory_order_release);
        scene_.markPayloadDiverged(node->id);
        LOG_INFO("Polygon cropped PointCloud '{}': {} -> {} points", node_name, num_points, filtered_count);

        // Disable the volume that supplied the crop, preserving any sibling ROI.
        const auto* source = scene_.getNodeById(source_volume_id);
        core::NodeId polygon_id = source && source->type == core::NodeType::CROP_POLYGON && source->parent_id == node->id
                                      ? source->id
                                      : scene_.getCropForRole(node->id, core::CropRole::Secondary, core::NodeType::CROP_POLYGON);
        if (polygon_id == core::NULL_NODE && source_volume_id == core::NULL_NODE)
            polygon_id = scene_.getCropPolygonForSplat(node->id);
        if (auto* const data = scene_.getCropPolygonData(polygon_id))
            data->enabled = false;

        op::undoHistory().push(std::make_unique<op::SceneGraphPatchEntry>(
            *this, "Crop Polygon", std::move(history_before),
            op::SceneGraphPatchEntry::captureState(*this, {node_name}, history_options)));
        scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
        if (services().renderingOrNull())
            services().renderingOrNull()->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY,
                                                    lfs::vis::FrameReason::SceneChange);
    }

    size_t SceneManager::applyDeleted() {
        const size_t removed = scene_.applyDeleted();
        if (removed > 0 && services().renderingOrNull()) {
            services().renderingOrNull()->markDirty(DirtyFlag::SPLATS | DirtyFlag::MESH | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
        }
        return removed;
    }

    bool SceneManager::renamePLY(std::string old_name, const std::string& new_name) {
        if (old_name.empty()) {
            return false;
        }
        const auto* node = scene_.getNode(old_name);
        if (!node)
            return false;
        return renameNode(node->id, new_name);
    }

    bool SceneManager::renameNode(const core::NodeId id, const std::string& new_name) {
        if (id == core::NULL_NODE) {
            return false;
        }

        if (new_name.empty())
            return false;
        const auto* node = scene_.getNodeById(id);
        if (!node)
            return false;
        const std::string old_name = node->name;
        assert(!old_name.empty());
        if (old_name == new_name) {
            return true;
        }
        if (const auto* existing = scene_.getNode(new_name); existing && existing->id != id) {
            LOG_WARN("Failed to rename '{}' to '{}' - name already exists", old_name, new_name);
            return false;
        }

        LOG_DEBUG("Renaming '{}' to '{}'", old_name, new_name);
        const auto history_before = op::SceneGraphMetadataEntry::captureNodes(*this, {old_name});

        const bool success = scene_.renameNode(id, new_name);

        if (success && old_name != new_name) {
            LOG_INFO("Successfully renamed '{}' to '{}'", old_name, new_name);
            pushSceneGraphMetadataHistoryEntry(
                *this,
                "Rename Node",
                history_before,
                op::SceneGraphMetadataEntry::captureNodes(*this, {new_name}));
        } else if (!success) {
            LOG_WARN("Failed to rename '{}' to '{}' - name may already exist", old_name, new_name);
        }

        return success;
    }

    void SceneManager::handleRenamePly(const cmd::RenamePLY& event) {
        renamePLY(event.old_name, event.new_name);
    }

    bool SceneManager::reparentNode(std::string node_name, std::string new_parent_name) {
        const auto* node = scene_.getNode(node_name);
        if (!node)
            return false;

        core::NodeId parent_id = core::NULL_NODE;
        if (!new_parent_name.empty()) {
            const auto* parent = scene_.getNode(new_parent_name);
            if (!parent)
                return false;
            parent_id = parent->id;
        }

        return reparentNode(node->id, parent_id);
    }

    bool SceneManager::reparentNode(const core::NodeId node_id, const core::NodeId new_parent_id) {
        const auto* node = scene_.getNodeById(node_id);
        if (!node)
            return false;
        if (const auto* locked = firstLockedNode(scene_, node_id)) {
            LOG_WARN("Cannot reparent '{}': node is locked", locked->name);
            return false;
        }
        const auto* parent = new_parent_id == core::NULL_NODE ? nullptr : scene_.getNodeById(new_parent_id);
        if (new_parent_id != core::NULL_NODE &&
            (!parent || !core::isSceneNodeParentCompatible(parent->type, node->type)))
            return false;

        const std::string node_name = node->name;
        std::string old_parent_name;
        if (node->parent_id != core::NULL_NODE) {
            if (const auto* p = scene_.getNodeById(node->parent_id)) {
                old_parent_name = p->name;
            }
        }
        const std::string new_parent_name = parent ? parent->name : std::string{};

        const auto history_before = op::SceneGraphMetadataEntry::captureNodes(*this, {node_name});

        if (!scene_.reparent(node_id, new_parent_id))
            return false;

        selection_.invalidateNodeMask();
        state::NodeReparented{.name = node_name, .old_parent = old_parent_name, .new_parent = new_parent_name}.emit();
        pushSceneGraphMetadataHistoryEntry(
            *this,
            "Reparent Node",
            history_before,
            op::SceneGraphMetadataEntry::captureNodes(*this, {node_name}));
        return true;
    }

    bool SceneManager::moveNode(const core::NodeId node_id, const core::NodeId new_parent_id, const int index) {
        const auto* node = scene_.getNodeById(node_id);
        if (!node)
            return false;
        if (const auto* locked = firstLockedNode(scene_, node_id)) {
            LOG_WARN("Cannot move '{}': node is locked", locked->name);
            return false;
        }
        const auto* parent = new_parent_id == core::NULL_NODE ? nullptr : scene_.getNodeById(new_parent_id);
        if (new_parent_id != core::NULL_NODE &&
            (!parent || !core::isSceneNodeParentCompatible(parent->type, node->type)))
            return false;

        const std::string node_name = node->name;
        std::string old_parent_name;
        if (node->parent_id != core::NULL_NODE) {
            if (const auto* p = scene_.getNodeById(node->parent_id))
                old_parent_name = p->name;
        }
        const std::string new_parent_name = parent ? parent->name : std::string{};

        const auto history_before = op::SceneGraphMetadataEntry::captureNodes(*this, {node_name});

        if (!scene_.moveNode(node_id, new_parent_id, index))
            return false;

        selection_.invalidateNodeMask();
        state::NodeReparented{.name = node_name, .old_parent = old_parent_name, .new_parent = new_parent_name}.emit();
        pushSceneGraphMetadataHistoryEntry(
            *this,
            "Move Node",
            history_before,
            op::SceneGraphMetadataEntry::captureNodes(*this, {node_name}));
        return true;
    }

    bool SceneManager::moveNodes(const std::vector<core::NodeId>& node_ids,
                                 const core::NodeId new_parent_id,
                                 const int index) {
        const auto* destination = new_parent_id == core::NULL_NODE ? nullptr : scene_.getNodeById(new_parent_id);
        if (node_ids.empty() ||
            (new_parent_id != core::NULL_NODE && !destination)) {
            return false;
        }

        std::vector<core::NodeId> ids;
        ids.reserve(node_ids.size());
        for (const core::NodeId id : node_ids) {
            if (!scene_.getNodeById(id) || std::ranges::find(ids, id) != ids.end())
                return false;
            if (destination &&
                !core::isSceneNodeParentCompatible(destination->type, scene_.getNodeById(id)->type))
                return false;
            if (lfs::core::is_skybox_handle(*scene_.getNodeById(id))) {
                return false;
            }
            if (const auto* locked = firstLockedNode(scene_, id)) {
                LOG_WARN("Cannot move '{}': node is locked", locked->name);
                return false;
            }
            ids.push_back(id);
        }

        const auto isSelected = [&ids](const core::NodeId id) {
            return std::ranges::find(ids, id) != ids.end();
        };
        for (const core::NodeId id : ids) {
            if (new_parent_id == id)
                return false;
            for (core::NodeId ancestor = new_parent_id; ancestor != core::NULL_NODE;) {
                if (ancestor == id)
                    return false;
                const auto* node = scene_.getNodeById(ancestor);
                if (!node)
                    return false;
                ancestor = node->parent_id;
            }
        }

        const auto siblings = [this](const core::NodeId parent) {
            if (parent == core::NULL_NODE) {
                std::vector<core::NodeId> result;
                for (const auto* node : scene_.getNodes()) {
                    if (node && node->parent_id == core::NULL_NODE)
                        result.push_back(node->id);
                }
                return result;
            }
            const auto* parent_node = scene_.getNodeById(parent);
            return parent_node ? parent_node->children : std::vector<core::NodeId>{};
        };

        const auto destination_before = siblings(new_parent_id);
        const int raw_index = index < 0 ? static_cast<int>(destination_before.size()) : index;
        int adjusted_index = std::clamp(raw_index, 0, static_cast<int>(destination_before.size()));
        int selected_before = 0;
        for (int i = 0; i < adjusted_index; ++i)
            selected_before += isSelected(destination_before[static_cast<size_t>(i)]) ? 1 : 0;
        adjusted_index -= selected_before;

        std::vector<core::NodeId> desired;
        desired.reserve(destination_before.size() + ids.size());
        for (const core::NodeId id : destination_before) {
            if (!isSelected(id))
                desired.push_back(id);
        }
        adjusted_index = std::clamp(adjusted_index, 0, static_cast<int>(desired.size()));
        desired.insert(desired.begin() + adjusted_index, ids.begin(), ids.end());

        std::vector<std::string> names;
        names.reserve(ids.size());
        for (const core::NodeId id : ids)
            names.push_back(scene_.getNodeById(id)->name);
        const auto before = op::SceneGraphMetadataEntry::captureNodes(*this, names);

        bool changed = false;
        for (size_t desired_index = 0; desired_index < desired.size(); ++desired_index) {
            const core::NodeId id = desired[desired_index];
            const auto current = siblings(new_parent_id);
            const auto current_it = std::ranges::find(current, id);
            if (current_it != current.end() &&
                static_cast<size_t>(std::distance(current.begin(), current_it)) == desired_index)
                continue;
            const int current_index = current_it == current.end()
                                          ? -1
                                          : static_cast<int>(std::distance(current.begin(), current_it));
            const int raw_target = static_cast<int>(desired_index) +
                                   (current_index >= 0 && current_index < static_cast<int>(desired_index) ? 1 : 0);
            changed |= scene_.moveNode(id, new_parent_id, raw_target);
        }
        if (!changed)
            return false;

        const auto after = op::SceneGraphMetadataEntry::captureNodes(*this, names);
        for (size_t i = 0; i < std::min(before.size(), after.size()); ++i) {
            state::NodeReparented{
                .name = after[i].name,
                .old_parent = before[i].parent_name,
                .new_parent = after[i].parent_name}
                .emit();
        }
        selection_.invalidateNodeMask();
        pushSceneGraphMetadataHistoryEntry(
            *this,
            std::format("Move {} nodes", ids.size()),
            before,
            after);
        return true;
    }

    bool SceneManager::groupNodes(const std::vector<core::NodeId>& node_ids) {
        if (node_ids.empty())
            return false;
        std::vector<core::NodeId> ids;
        for (const core::NodeId id : node_ids) {
            const auto* node = scene_.getNodeById(id);
            if (!node || std::ranges::find(ids, id) != ids.end())
                return false;
            ids.push_back(id);
        }

        const core::NodeId parent_id = scene_.getNodeById(ids.front())->parent_id;
        const auto* parent = parent_id == core::NULL_NODE ? nullptr : scene_.getNodeById(parent_id);
        const auto siblings = [&] {
            if (parent)
                return parent->children;
            std::vector<core::NodeId> roots;
            for (const auto* node : scene_.getNodes())
                if (node && node->parent_id == core::NULL_NODE)
                    roots.push_back(node->id);
            return roots;
        }();
        for (const core::NodeId id : ids)
            if (scene_.getNodeById(id)->parent_id != parent_id)
                return false;
        for (const core::NodeId id : ids) {
            if (const auto* candidate = scene_.getNodeById(id); candidate && lfs::core::is_skybox_handle(*candidate)) {
                return false;
            }
            if (const auto* locked = firstLockedNode(scene_, id)) {
                LOG_WARN("Cannot group '{}': node is locked", locked->name);
                return false;
            }
        }
        std::ranges::sort(ids, [&](const core::NodeId lhs, const core::NodeId rhs) {
            return std::ranges::find(siblings, lhs) < std::ranges::find(siblings, rhs);
        });
        int first_index = static_cast<int>(siblings.size());
        for (const core::NodeId id : ids) {
            const auto it = std::ranges::find(siblings, id);
            if (it != siblings.end())
                first_index = std::min(first_index, static_cast<int>(std::distance(siblings.begin(), it)));
        }

        const auto roots_before = [&] {
            std::vector<core::NodeId> roots;
            for (const auto* node : scene_.getNodes())
                if (node && node->parent_id == core::NULL_NODE)
                    roots.push_back(node->id);
            return roots;
        }();
        const auto options = sceneGraphCaptureOptions(true, true);
        auto before = op::SceneGraphPatchEntry::captureStateByIds(*this, roots_before, options);
        const auto group_id = scene_.addGroup(
            makeUniqueNodeName(scene_, LOC("scene.new_group_name")), parent_id);
        if (group_id == core::NULL_NODE)
            return false;
        (void)scene_.moveNode(group_id, parent_id, first_index);
        for (size_t i = 0; i < ids.size(); ++i)
            if (!scene_.moveNode(ids[i], group_id, static_cast<int>(i)))
                return false;
        selection_.invalidateNodeMask();
        pushSceneGraphHistoryEntryByIds(*this, "Group Selected", std::move(before), scene_.getRootNodes(), options);
        return true;
    }

    bool SceneManager::ungroupNode(const core::NodeId node_id) {
        const auto* group = scene_.getNodeById(node_id);
        if (!group || group->type != core::NodeType::GROUP)
            return false;
        if (const auto* locked = firstLockedNode(scene_, node_id)) {
            LOG_WARN("Cannot ungroup '{}': node is locked", locked->name);
            return false;
        }
        const auto roots_before = [&] {
            std::vector<core::NodeId> roots;
            for (const auto* node : scene_.getNodes())
                if (node && node->parent_id == core::NULL_NODE)
                    roots.push_back(node->id);
            return roots;
        }();
        const auto options = sceneGraphCaptureOptions(true, true);
        auto before = op::SceneGraphPatchEntry::captureStateByIds(*this, roots_before, options);
        const core::NodeId parent_id = group->parent_id;
        const int group_index = [&] {
            const auto siblings = parent_id == core::NULL_NODE ? roots_before : scene_.getNodeById(parent_id)->children;
            return static_cast<int>(std::distance(siblings.begin(), std::ranges::find(siblings, node_id)));
        }();
        const auto children = group->children;
        for (size_t i = 0; i < children.size(); ++i)
            if (!scene_.moveNode(children[i], parent_id, group_index + static_cast<int>(i)))
                return false;
        if (!scene_.getNodeById(node_id))
            return false;
        scene_.removeNodeById(node_id, false);
        selection_.invalidateNodeMask();
        pushSceneGraphHistoryEntryByIds(*this, "Ungroup", std::move(before), scene_.getRootNodes(), options);
        return true;
    }

    std::string SceneManager::addGroupNode(const std::string& name, const std::string& parent_name) {
        core::NodeId parent_id = core::NULL_NODE;
        if (!parent_name.empty()) {
            const auto* parent = scene_.getNode(parent_name);
            if (!parent)
                return {};
            parent_id = parent->id;
        }
        return addGroupNode(name, parent_id);
    }

    std::string SceneManager::addGroupNode(const std::string& name, const core::NodeId parent_id) {
        if (name.empty())
            return {};
        const auto* parent = parent_id == core::NULL_NODE ? nullptr : scene_.getNodeById(parent_id);
        if (parent_id != core::NULL_NODE &&
            (!parent || !core::isSceneNodeParentCompatible(parent->type, core::NodeType::GROUP)))
            return {};

        const std::string unique_name = makeUniqueNodeName(scene_, name);
        const auto history_options = sceneGraphCaptureOptions(false, true);
        auto history_before = op::SceneGraphPatchEntry::captureState(*this, {}, history_options);
        const core::NodeId group_id = scene_.addGroup(unique_name, parent_id);
        if (group_id == core::NULL_NODE)
            return {};
        if (getContentType() == ContentType::Empty) {
            changeContentType(ContentType::SplatFiles);
            python::set_application_scene(&scene_);
        }
        selection_.invalidateNodeMask();
        state::PLYAdded{
            .name = unique_name,
            .uuid = scene_.getNodeUuid(group_id),
            .node_gaussians = 0,
            .total_gaussians = scene_.getTotalGaussianCount(),
            .is_visible = true,
            .parent_name = parent ? parent->name : std::string{},
            .is_group = true,
            .node_type = static_cast<int>(core::NodeType::GROUP)}
            .emit();
        pushSceneGraphHistoryEntry(*this, "Add Group", std::move(history_before), {unique_name}, history_options);
        return unique_name;
    }

    std::string SceneManager::addPlySequenceNode(const std::string& name, const std::string& parent_name, const size_t frame_count) {
        core::NodeId parent_id = core::NULL_NODE;
        if (!parent_name.empty()) {
            const auto* parent = scene_.getNode(parent_name);
            if (!parent)
                return {};
            parent_id = parent->id;
        }

        const auto* parent = parent_id == core::NULL_NODE ? nullptr : scene_.getNodeById(parent_id);
        const std::string sequence_name = makeUniqueNodeName(scene_, name.empty() ? "PLY Sequence" : name);

        const core::NodeId sequence_id = scene_.addPlySequence(sequence_name, parent_id, frame_count);
        if (sequence_id == core::NULL_NODE)
            return {};

        if (getContentType() == ContentType::Empty) {
            changeContentType(ContentType::SplatFiles);
            python::set_application_scene(&scene_);
        }

        selection_.invalidateNodeMask();
        state::PLYAdded{
            .name = sequence_name,
            .uuid = scene_.getNodeUuid(sequence_id),
            .node_gaussians = frame_count,
            .total_gaussians = scene_.getTotalGaussianCount(),
            .is_visible = true,
            .parent_name = parent ? parent->name : std::string{},
            .is_group = true,
            .node_type = static_cast<int>(core::NodeType::PLY_SEQUENCE)}
            .emit();
        return sequence_name;
    }

    lfs::io::SplatTensorAllocator SceneManager::makeExternalSplatAllocator() const {
        return makeViewerSplatTensorAllocator();
    }

    std::string SceneManager::addGeneratedSplatNode(std::unique_ptr<core::SplatData> model,
                                                    const std::string& source_name,
                                                    const std::string& desired_name,
                                                    const bool select_new_node, const std::string& history_label,
                                                    const std::optional<glm::mat4> initial_transform) {
        if (!model) {
            LOG_ERROR("Cannot add generated splat node: model is null");
            return {};
        }

        core::NodeId parent_id = core::NULL_NODE;
        std::string parent_name;
        glm::mat4 local_transform{1.0f};
        bool visible = true;
        bool locked = false;
        bool training_enabled = true;

        if (const auto* source = scene_.getNode(source_name)) {
            local_transform = source->local_transform.get();
            visible = source->visible.get();
            locked = source->locked.get();
            training_enabled = source->training_enabled;
            if (source->parent_id != core::NULL_NODE) {
                parent_id = source->parent_id;
                if (const auto* parent = scene_.getNodeById(parent_id);
                    parent && parent->type == core::NodeType::PLY_SEQUENCE) {
                    // A derived still must not become an extra frame in the player's sequence.
                    parent_id = parent->parent_id;
                    local_transform = parent->local_transform.get() * local_transform;
                    visible = parent->visible.get();
                }
                if (const auto* parent = scene_.getNodeById(parent_id)) {
                    parent_name = parent->name;
                }
            }
        }

        if (initial_transform)
            local_transform = *initial_transform;
        const std::string generated_name = makeUniqueNodeName(scene_, desired_name.empty() ? "Simplified Splat" : desired_name);

        if (auto allocator = makeExternalSplatAllocator()) {
            if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*model, allocator); !migrated) {
                LOG_ERROR("Failed to prepare generated splat node '{}' for rendering: {}",
                          generated_name,
                          migrated.error().format());
                return {};
            }
            scene_.setCombinedModelAllocator(std::move(allocator));
        }

        const auto history_options = sceneGraphCaptureOptions(true, false);
        auto history_before = op::SceneGraphPatchEntry::captureState(*this, {}, history_options);

        const core::NodeId node_id = scene_.addSplat(generated_name, std::move(model), parent_id);
        if (node_id == core::NULL_NODE) {
            LOG_ERROR("Failed to add generated splat node '{}'", generated_name);
            return {};
        }

        if (auto* added = scene_.getNodeById(node_id)) {
            added->local_transform.setQuiet(local_transform);
            added->visible.setQuiet(visible);
            added->locked.setQuiet(locked);
            added->training_enabled = training_enabled;
            added->transform_dirty = true;
            scene_.markPayloadDiverged(node_id);
        }

        if (getContentType() == ContentType::Empty) {
            changeContentType(ContentType::SplatFiles);
            python::set_application_scene(&scene_);
        }

        selection_.invalidateNodeMask();
        if (select_new_node) {
            selectNode(node_id);
        }

        if (const auto* added = scene_.getNodeById(node_id)) {
            state::PLYAdded{
                .name = generated_name,
                .uuid = added->uuid,
                .node_gaussians = added->gaussian_count.load(std::memory_order_acquire),
                .total_gaussians = scene_.getTotalGaussianCount(),
                .is_visible = added->visible,
                .parent_name = parent_name,
                .is_group = false,
                .node_type = static_cast<int>(added->type)}
                .emit();
        }

        pushSceneGraphHistoryEntry(*this, history_label, std::move(history_before), {generated_name}, history_options,
                                   {scene_.getNodeUuid(node_id)});
        return generated_name;
    }

    std::string SceneManager::duplicateNodeTree(const core::NodeId id) {
        if (id == core::NULL_NODE) {
            return {};
        }

        const auto* src = scene_.getNodeById(id);
        if (!src)
            return {};
        if (lfs::core::is_skybox_handle(*src)) {
            return {};
        }
        if (const auto* locked = firstLockedNode(scene_, id)) {
            LOG_WARN("Cannot duplicate '{}': node is locked", locked->name);
            return {};
        }
        const std::string node_name = src->name;
        assert(!node_name.empty());

        auto* const gui = services().sceneOrNull() == this ? services().guiOrNull() : nullptr;
        auto* const sequencer = gui ? &gui->sequencerUI() : nullptr;
        const auto clips = sequencer ? sequencer->numberedPlyClips() : std::vector<const PlySequenceClip*>{};
        const auto find_clip = [&](const core::NodeId container) -> const PlySequenceClip* {
            const auto it = std::ranges::find_if(clips, [&](const PlySequenceClip* candidate) {
                return resolvePlySequenceNode(scene_, candidate->node_uuid, candidate->node_name).value_or(core::NULL_NODE) == container;
            });
            return it == clips.end() ? nullptr : *it;
        };
        std::unordered_set<core::NodeId> streamed_frames;
        if (const auto* parent = scene_.getNodeById(src->parent_id);
            src->type == core::NodeType::SPLAT && parent && parent->type == core::NodeType::PLY_SEQUENCE) {
            if (const auto* clip = find_clip(parent->id);
                clip && std::ranges::any_of(clip->frames, [&](const PlySequenceFrame& frame) {
                    return resolvePlySequenceNode(scene_, frame.node_uuid, frame.node_name).value_or(core::NULL_NODE) == id;
                }))
                streamed_frames.insert(id);
        }
        struct SequenceSource {
            core::NodeId container;
            const PlySequenceClip* clip;
            std::vector<core::NodeId> frames;
        };
        std::vector<SequenceSource> sequences;
        std::vector<core::NodeId> pending{id};
        while (!pending.empty()) {
            const auto* node = scene_.getNodeById(pending.back());
            pending.pop_back();
            if (!node)
                continue;
            if (node->type == core::NodeType::PLY_SEQUENCE) {
                const auto* clip = find_clip(node->id);
                if (!clip || clip->frames.empty()) {
                    LOG_WARN("Cannot duplicate PLY sequence '{}': its playback source is missing", node->name);
                    return {};
                }
                SequenceSource source{node->id, clip, {}};
                source.frames.reserve(source.clip->frames.size());
                for (const auto& frame : source.clip->frames) {
                    const auto resolved = resolvePlySequenceNode(scene_, frame.node_uuid, frame.node_name);
                    const auto* child = resolved ? scene_.getNodeById(*resolved) : nullptr;
                    if (!child || child->parent_id != node->id || child->type != core::NodeType::SPLAT ||
                        (child->payload_diverged && !child->model)) {
                        LOG_WARN("Cannot duplicate PLY sequence '{}': frame '{}' is unavailable", node->name, frame.node_name);
                        return {};
                    }
                    source.frames.push_back(child->id);
                    streamed_frames.insert(child->id);
                }
                sequences.push_back(std::move(source));
            }
            pending.insert(pending.end(), node->children.begin(), node->children.end());
        }

        auto history_options = sceneGraphCaptureOptions(false, false);
        // An appended source can load or seek between duplicate and undo.
        // Capture only the new subtree in a streaming scene.
        history_options.preserve_stream_frame_visibility = !clips.empty();
        auto history_before = op::SceneGraphPatchEntry::captureStateByIds(
            *this, clips.empty() ? scene_.getRootNodes() : std::vector<core::NodeId>{}, history_options);
        std::unordered_map<core::NodeId, core::NodeId> duplicated_nodes;
        const std::string new_name = scene_.duplicateNode(node_name, sequences.empty() ? nullptr : &duplicated_nodes, streamed_frames);
        if (new_name.empty())
            return {};

        if (auto allocator = makeExternalSplatAllocator()) {
            bool migrated_any = false;
            bool migration_failed = false;
            std::function<void(core::NodeId)> migrate_tree = [&](const core::NodeId id) {
                if (migration_failed)
                    return;
                auto* node = scene_.getNodeById(id);
                if (!node)
                    return;
                if (node->model) {
                    if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*node->model, allocator); !migrated) {
                        LOG_ERROR("Failed to prepare duplicated splat node '{}' for rendering: {}",
                                  node->name,
                                  migrated.error().format());
                        migration_failed = true;
                        return;
                    }
                    migrated_any = true;
                }
                const auto children = node->children;
                for (const core::NodeId child_id : children)
                    migrate_tree(child_id);
            };

            const core::NodeId new_id = scene_.getNodeIdByName(new_name);
            if (new_id != core::NULL_NODE)
                migrate_tree(new_id);
            if (migrated_any) {
                scene_.setCombinedModelAllocator(std::move(allocator));
                scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
            }
        }
        std::vector<PlySequenceClip> duplicated_clips;
        duplicated_clips.reserve(sequences.size());
        for (const auto& source : sequences) {
            const auto* container = scene_.getNodeById(duplicated_nodes.at(source.container));
            PlySequenceClip clip = *source.clip;
            clip.node_name = container->name;
            clip.node_uuid = container->uuid;
            for (size_t i = 0; i < clip.frames.size(); ++i) {
                auto& frame = clip.frames[i];
                const auto* copy = scene_.getNodeById(duplicated_nodes.at(source.frames[i]));
                frame.node_name = copy->name;
                frame.node_uuid = copy->uuid;
                setPlyPath(copy->uuid, frame.path);
            }
            duplicated_clips.push_back(std::move(clip));
        }
        if (!duplicated_clips.empty() && !registerDuplicatedPlyClips(*sequencer, duplicated_clips)) {
            LOG_ERROR("Failed to register duplicated playback sources for '{}'", new_name);
            if (const auto cleanup = removeNodeImpl(scene_.getNodeIdByName(new_name), false, HistoryMode::Skip); !cleanup)
                LOG_ERROR("Failed to clean up duplicated node '{}': {}", new_name, cleanup.error());
            return {};
        }
        selection_.invalidateNodeMask();

        // Emit PLYAdded for duplicated node tree
        std::function<void(const std::string&, const std::string&)> emit_added =
            [&](const std::string& n, const std::string& pn) {
                const auto* node = scene_.getNode(n);
                if (!node)
                    return;

                state::PLYAdded{
                    .name = node->name,
                    .uuid = node->uuid,
                    .node_gaussians = node->gaussian_count.load(std::memory_order_acquire),
                    .total_gaussians = scene_.getTotalGaussianCount(),
                    .is_visible = node->visible,
                    .parent_name = pn,
                    .is_group = isContainerNodeType(node->type),
                    .node_type = static_cast<int>(node->type)}
                    .emit();

                for (const core::NodeId cid : node->children) {
                    if (const auto* c = scene_.getNodeById(cid)) {
                        emit_added(c->name, node->name);
                    }
                }
            };

        const auto* duplicated = scene_.getNode(new_name);
        const auto duplicated_id = duplicated->id;
        const auto* parent = scene_.getNodeById(duplicated->parent_id);
        emit_added(new_name, parent ? parent->name : std::string{});
        std::vector<core::Uuid> duplicated_payload_uuids;
        collectSubtreeUuids(scene_, scene_.getNodeIdByName(new_name), duplicated_payload_uuids);
        if (duplicated_clips.empty()) {
            pushSceneGraphHistoryEntryByIds(*this, "Duplicate Node", std::move(history_before),
                                            clips.empty() ? scene_.getRootNodes() : std::vector{duplicated_id},
                                            history_options, duplicated_payload_uuids);
        } else {
            history_options.payload_uuids = std::move(duplicated_payload_uuids);
            auto history_after = op::SceneGraphPatchEntry::captureStateByIds(*this, {duplicated_id}, history_options);
            op::undoHistory().push(std::make_unique<DuplicatePlySequenceEntry>(
                *this, std::move(history_before), std::move(history_after), std::move(duplicated_clips)));
        }
        return new_name;
    }

    std::string SceneManager::duplicateNodeTree(std::string name) {
        const core::NodeId id = scene_.getNodeIdByName(name);
        if (id == core::NULL_NODE) {
            return {};
        }
        return duplicateNodeTree(id);
    }

    std::string SceneManager::mergeGroupNode(const core::NodeId group_id) {
        if (group_id == core::NULL_NODE) {
            return {};
        }

        const auto* group = scene_.getNodeById(group_id);
        if (!group) {
            return {};
        }
        const std::string group_name = group->name;
        assert(!group_name.empty());
        if (group->type != core::NodeType::GROUP) {
            return {};
        }
        if (const auto* locked = firstLockedNode(scene_, group_id)) {
            LOG_WARN("Cannot merge '{}': node is locked", locked->name);
            return {};
        }

        const auto splats = core::collectGroupMergeInputs(scene_, group_id);
        if (!splats) {
            LOG_WARN("Cannot merge '{}': {}", group_name, splats.error());
            return {};
        }

        const auto removal_impact = classifyTrainingRemovalImpact(group_id);
        if (const auto allowed = validateNodeRemoval(group_id, removal_impact); !allowed) {
            LOG_WARN("Cannot merge '{}': {}", group_name, allowed.error());
            return {};
        }
        const bool merges_training_model = removal_impact == TrainingRemovalImpact::TrainingModel;
        const auto history_options = sceneGraphCaptureOptions(true, merges_training_model);
        const core::Uuid group_uuid = group->uuid;
        const core::NodeId parent_id = group->parent_id;
        const bool group_visible = group->visible;

        std::string parent_name;
        if (parent_id != core::NULL_NODE) {
            if (const auto* p = scene_.getNodeById(parent_id)) {
                parent_name = p->name;
            }
        }

        // Check if the group being merged is currently selected
        const bool was_selected = selection_.isNodeSelected(group_id);

        const auto removal_plan = core::planGroupMergeRemoval(scene_, group_id);
        std::vector<std::pair<std::string, core::Uuid>> children_to_remove;
        std::vector<core::Uuid> uuids_to_remove{group_uuid};
        for (const auto id : removal_plan.removed) {
            if (id == group_id)
                continue;
            const auto* child = scene_.getNodeById(id);
            children_to_remove.emplace_back(child->name, child->uuid);
            uuids_to_remove.push_back(child->uuid);
        }

        auto history_options_with_payload = history_options;
        std::vector<core::Uuid> payload_uuids;
        for (const core::NodeId id : removal_plan.removed) {
            const auto* node = scene_.getNodeById(id);
            if (node && node->type != core::NodeType::SPLAT) {
                payload_uuids.push_back(node->uuid);
            }
        }
        // The splat models are detached and attached to this snapshot after a
        // successful merge. Cloning them here only duplicates their full payload
        // during the peak-memory merge operation; on failure the untouched scene
        // already owns the originals, so this snapshot is discarded. Retain the
        // small payloads of removed helper nodes, such as crop boxes.
        history_options_with_payload.payload_uuids = std::move(payload_uuids);
        auto history_before = op::SceneGraphPatchEntry::captureStateByIds(
            *this, scene_.getRootNodes(), history_options_with_payload);

        std::unique_ptr<core::SplatData> merged_model;
        try {
            merged_model = core::Scene::mergeSplatsWithTransforms(*splats, core::Scene::MergeStorageMode::CloneGroupPlayback);
        } catch (const core::MemoryAllocationError& error) {
            LOG_ERROR("Failed to merge group '{}': {}", group_name, error.what());
            try {
                lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                    .error = core::to_error(error.failure(), LFS_SOURCE_SITE_CURRENT()),
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id = lfs::OperationId::generate(),
                });
            } catch (...) {
                LOG_ERROR("Unable to publish the merge allocation failure notification");
            }
            return {};
        } catch (const std::exception& error) {
            LOG_WARN("Failed to merge group '{}': {}", group_name, error.what());
            publishSceneOperationToast(error.what(), LFS_SOURCE_SITE_CURRENT());
            return {};
        }
        if (!merged_model) {
            LOG_WARN("Failed to merge group '{}'", group_name);
            return {};
        }

        if (auto allocator = makeExternalSplatAllocator()) {
            if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*merged_model, allocator); !migrated) {
                LOG_ERROR("Failed to prepare merged group '{}' for rendering: {}",
                          group_name,
                          migrated.error().format());
                return {};
            }
            scene_.setCombinedModelAllocator(std::move(allocator));
        }

        if (merges_training_model) {
            if (auto* trainer = services().trainerOrNull(); trainer && trainer->hasTrainer()) {
                if (!trainer->clearTrainer()) {
                    LOG_WARN("Cannot merge '{}' while its training worker is stopping", group_name);
                    return {};
                }
            }
        }

        if (was_selected) {
            selection_.removeFromSelection(group_id);
        }

        core::NodeId merged_id = core::NULL_NODE;
        std::vector<std::pair<core::Uuid, std::unique_ptr<core::SplatData>>> detached_models;
        {
            std::lock_guard lock(state_mutex_);
            for (const core::Uuid& uuid : uuids_to_remove) {
                splat_paths_.erase(uuid);
            }
        }
        {
            core::Scene::Transaction txn(scene_);
            detached_models = scene_.detachSplatModelsForRemoval(group_id, false);
            attachDetachedSplatModels(history_before, detached_models);
            core::removeGroupForMerge(scene_, removal_plan);
            merged_id = scene_.addSplat(group_name, std::move(merged_model), parent_id);
            if (merged_id != core::NULL_NODE) {
                if (auto* merged = scene_.getNodeById(merged_id))
                    merged->visible.setQuiet(group_visible);
                if (merges_training_model)
                    changeContentType(ContentType::SplatFiles);
                scene_.markPayloadDiverged(merged_id);
            }
        }
        const auto emit_removed_events = [&] {
            for (const auto& [child_name, child_uuid] : children_to_remove) {
                state::PLYRemoved{
                    .name = child_name,
                    .uuid = child_uuid,
                    .children_kept = false,
                    .parent_of_removed = {},
                    .from_history = false,
                }
                    .emit();
            }

            state::PLYRemoved{
                .name = group_name,
                .uuid = group_uuid,
                .children_kept = false,
                .parent_of_removed = {},
                .from_history = false,
            }
                .emit();
        };
        if (merged_id == core::NULL_NODE) {
            LOG_ERROR("Failed to add merged group '{}'", group_name);
            emit_removed_events();
            pushSceneGraphHistoryEntryByIds(*this, "Merge Group", std::move(history_before),
                                            scene_.getRootNodes(), history_options_with_payload);
            return {};
        }
        const auto* merged_node = scene_.getNodeById(merged_id);
        assert(merged_node);
        if (merged_node->model && merged_node->model->has_temporal_motion()) {
            if (auto* gui = services().sceneOrNull() == this ? services().guiOrNull() : nullptr)
                gui->sequencerUI().transferMergedTemporalPreview(uuids_to_remove, merged_node->uuid);
        }
        selection_.invalidateNodeMask();

        emit_removed_events();

        // Emit PLYAdded for merged node
        const auto* merged = scene_.getNode(group_name);
        if (merged) {
            state::PLYAdded{
                .name = merged->name,
                .uuid = merged->uuid,
                .node_gaussians = merged->gaussian_count.load(std::memory_order_acquire),
                .total_gaussians = scene_.getTotalGaussianCount(),
                .is_visible = merged->visible,
                .parent_name = parent_name,
                .is_group = false,
                .node_type = static_cast<int>(merged->type)}
                .emit();

            // Re-select the merged node if the group was selected
            if (was_selected) {
                {
                    assert(merged_id != core::NULL_NODE);
                    selection_.addToSelection(merged_id);
                }
                ui::NodeSelected{
                    .path = group_name,
                    .type = "PLY",
                    .metadata = {{"name", group_name}}}
                    .emit();
            }
        }

        if (removal_plan.kept > 0) {
            lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                .error = lfs::make_error({
                    .code = lfs::ErrorCode::FailedPrecondition,
                    .domain = lfs::ErrorDomain::App,
                    .severity = lfs::Severity::Info,
                    .user_message = LOCF("notification.merge_nodes_kept", removal_plan.kept),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }),
                .surface = lfs::ErrorSurface::StatusOnly,
                .actions = {},
                .operation_id = lfs::OperationId::generate(),
            });
        }

        LOG_INFO("Merged group '{0}' -> '{0}'", group_name);
        pushSceneGraphHistoryEntryByIds(*this, "Merge Group", std::move(history_before),
                                        scene_.getRootNodes(), history_options_with_payload,
                                        {scene_.getNodeUuid(merged_id)});
        return group_name;
    }

    std::string SceneManager::mergeGroupNode(std::string name) {
        const core::NodeId group_id = scene_.getNodeIdByName(name);
        if (group_id == core::NULL_NODE) {
            return {};
        }
        return mergeGroupNode(group_id);
    }

    void SceneManager::handleAddCropBox(std::string node_name) {
        const auto* node = scene_.getNode(node_name);
        if (!node)
            return;
        handleAddCropBox(node->id);
    }

    void SceneManager::handleAddCropBox(const core::NodeId node_id) {
        const auto* target = scene_.getNodeById(node_id);
        if (!target)
            return;
        const core::NodeId parent_id =
            (target->type == core::NodeType::CROPBOX || target->type == core::NodeType::ELLIPSOID ||
             target->type == core::NodeType::CROP_POLYGON)
                ? target->parent_id
                : node_id;

        const auto role = requestedCropRole(*target, scene_.getNodeById(parent_id));
        auto cropbox_id = cap::ensureCropBox(*this, services().renderingOrNull(), parent_id, role);
        if (!cropbox_id) {
            const auto* parent = scene_.getNodeById(parent_id);
            LOG_WARN("Failed to add cropbox for '{}': {}",
                     parent ? parent->name : std::format("id {}", parent_id),
                     cropbox_id.error());
            return;
        }

        const auto* cropbox = scene_.getNodeById(*cropbox_id);
        const auto* parent = scene_.getNodeById(parent_id);
        if (!cropbox || !parent)
            return;

        if (!cropbox->visible) {
            setNodeVisibilityTransient(*cropbox_id, true);
        }

        selectNode(*cropbox_id);
        activateCropToolShape("box", role);

        LOG_INFO("Added cropbox '{}' as child of '{}'", cropbox->name, parent->name);
    }

    void SceneManager::handleAddCropEllipsoid(std::string node_name) {
        const auto* node = scene_.getNode(node_name);
        if (!node)
            return;
        handleAddCropEllipsoid(node->id);
    }

    void SceneManager::handleAddCropEllipsoid(const core::NodeId node_id) {
        const auto* target = scene_.getNodeById(node_id);
        if (!target)
            return;
        const core::NodeId parent_id =
            (target->type == core::NodeType::CROPBOX || target->type == core::NodeType::ELLIPSOID ||
             target->type == core::NodeType::CROP_POLYGON)
                ? target->parent_id
                : node_id;

        const auto* owner = scene_.getNodeById(parent_id);
        const auto role = requestedCropRole(*target, owner);
        if (rejectsRoiEllipsoid(scene_, owner, role)) {
            LOG_WARN("The training ROI of '{}' cannot be an ellipsoid; use a box or polygon", owner->name);
            return;
        }
        auto ellipsoid_id = cap::ensureEllipsoid(*this, services().renderingOrNull(), parent_id, role);
        if (!ellipsoid_id) {
            const auto* parent = scene_.getNodeById(parent_id);
            LOG_WARN("Failed to add ellipsoid for '{}': {}",
                     parent ? parent->name : std::format("id {}", parent_id),
                     ellipsoid_id.error());
            return;
        }

        const auto* ellipsoid = scene_.getNodeById(*ellipsoid_id);
        const auto* parent = scene_.getNodeById(parent_id);
        if (!ellipsoid || !parent)
            return;

        if (!ellipsoid->visible) {
            setNodeVisibilityTransient(*ellipsoid_id, true);
        }

        selectNode(*ellipsoid_id);
        activateCropToolShape("ellipsoid", role);

        LOG_INFO("Added ellipsoid '{}' as child of '{}'", ellipsoid->name, parent->name);
    }

    void SceneManager::handleResetCropBox() {
        auto cropbox_id = cap::resolveCropBoxId(*this, std::nullopt);
        if (!cropbox_id) {
            LOG_WARN("No cropbox selected for reset: {}", cropbox_id.error());
            return;
        }

        if (auto result = cap::resetCropBox(*this, services().renderingOrNull(), *cropbox_id); !result) {
            LOG_WARN("Failed to reset cropbox: {}", result.error());
            return;
        }

        if (const auto* cropbox = scene_.getNodeById(*cropbox_id)) {
            LOG_INFO("Reset cropbox '{}'", cropbox->name);
        }
    }

    void SceneManager::handleResetEllipsoid() {
        auto ellipsoid_id = cap::resolveEllipsoidId(*this, std::nullopt);
        if (!ellipsoid_id) {
            LOG_WARN("No ellipsoid selected for reset: {}", ellipsoid_id.error());
            return;
        }

        if (auto result = cap::resetEllipsoid(*this, services().renderingOrNull(), *ellipsoid_id); !result) {
            LOG_WARN("Failed to reset ellipsoid: {}", result.error());
            return;
        }

        if (const auto* ellipsoid = scene_.getNodeById(*ellipsoid_id)) {
            LOG_INFO("Reset ellipsoid '{}'", ellipsoid->name);
        }
    }
    void SceneManager::updateCropBoxToFitScene(const bool use_percentile) {
        auto cropbox_id = cap::resolveCropBoxId(*this, std::nullopt);
        if (!cropbox_id) {
            LOG_WARN("No cropbox found in selection: {}", cropbox_id.error());
            return;
        }

        if (auto result = cap::fitCropBoxToParent(*this, services().renderingOrNull(), *cropbox_id, use_percentile);
            !result) {
            LOG_WARN("Failed to fit cropbox: {}", result.error());
            return;
        }

        const auto* cropbox = scene_.getNodeById(*cropbox_id);
        const auto* parent = cropbox ? scene_.getNodeById(cropbox->parent_id) : nullptr;
        if (cropbox && parent) {
            LOG_INFO("Fit '{}' to '{}'", cropbox->name, parent->name);
        }
    }

    void SceneManager::updateEllipsoidToFitScene(const bool use_percentile) {
        auto ellipsoid_id = cap::resolveEllipsoidId(*this, std::nullopt);
        if (!ellipsoid_id) {
            LOG_WARN("No ellipsoid found in selection: {}", ellipsoid_id.error());
            return;
        }

        if (auto result = cap::fitEllipsoidToParent(*this, services().renderingOrNull(), *ellipsoid_id, use_percentile);
            !result) {
            LOG_WARN("Failed to fit ellipsoid: {}", result.error());
            return;
        }

        const auto* ellipsoid = scene_.getNodeById(*ellipsoid_id);
        const auto* parent = ellipsoid ? scene_.getNodeById(ellipsoid->parent_id) : nullptr;
        if (ellipsoid && parent) {
            LOG_INFO("Fit '{}' to '{}'", ellipsoid->name, parent->name);
        }
    }
    SceneManager::ClipboardEntry::HierarchyNode SceneManager::copyNodeHierarchy(const core::SceneNode* node) {
        ClipboardEntry::HierarchyNode result;
        result.name = node->name;
        result.type = node->type;
        result.local_transform = node->local_transform.get();
        result.visible = node->visible;
        result.locked = node->locked;
        result.point_cloud_source = node->point_cloud_source;
        result.collision = node->collision;

        if (node->model && node->model->size() > 0) {
            if (node->model->has_deleted_mask() &&
                node->model->deleted().numel() == static_cast<size_t>(node->model->size())) {
                const auto keep = node->model->deleted().logical_not();
                if (keep.count_nonzero() > 0)
                    result.data = cloneSplatDataToCpu(lfs::core::extract_by_mask(*node->model, keep));
            } else {
                result.data = cloneSplatDataToCpu(*node->model);
            }
        }

        if (node->mesh) {
            result.mesh = cloneMeshData(*node->mesh);
        }

        if (node->cropbox) {
            result.cropbox = std::make_unique<core::CropBoxData>(*node->cropbox);
        }
        if (node->ellipsoid) {
            result.ellipsoid = std::make_unique<core::EllipsoidData>(*node->ellipsoid);
        }

        for (const core::NodeId child_id : node->children) {
            if (const auto* child = scene_.getNodeById(child_id)) {
                result.children.push_back(copyNodeHierarchy(child));
            }
        }

        return result;
    }

    void SceneManager::pasteNodeHierarchy(const ClipboardEntry::HierarchyNode& src, const core::NodeId parent_id) {
        for (const auto& child : src.children) {
            if (child.type == core::NodeType::CROPBOX && child.cropbox) {
                const core::NodeId cropbox_id = scene_.getOrCreateCropBoxForSplat(parent_id);
                if (cropbox_id == core::NULL_NODE)
                    continue;

                const auto* cropbox_info = scene_.getNodeById(cropbox_id);
                if (!cropbox_info)
                    continue;

                auto* cropbox_node = scene_.getMutableNode(cropbox_info->name);
                if (cropbox_node && cropbox_node->cropbox) {
                    *cropbox_node->cropbox = *child.cropbox;
                    cropbox_node->local_transform.setQuiet(child.local_transform);
                    cropbox_node->transform_dirty = true;
                }
            } else if (child.type == core::NodeType::ELLIPSOID && child.ellipsoid) {
                core::NodeId ellipsoid_id = scene_.getEllipsoidForSplat(parent_id);
                if (ellipsoid_id == core::NULL_NODE)
                    ellipsoid_id = scene_.addEllipsoid(child.name, parent_id);
                if (ellipsoid_id == core::NULL_NODE)
                    continue;

                const auto* ellipsoid_info = scene_.getNodeById(ellipsoid_id);
                if (!ellipsoid_info)
                    continue;

                auto* ellipsoid_node = scene_.getMutableNode(ellipsoid_info->name);
                if (ellipsoid_node && ellipsoid_node->ellipsoid) {
                    *ellipsoid_node->ellipsoid = *child.ellipsoid;
                    ellipsoid_node->local_transform.setQuiet(child.local_transform);
                    ellipsoid_node->transform_dirty = true;
                }
            }
        }
    }

    bool SceneManager::hasClipboard() const {
        return clipboard_kind_ == ClipboardKind::Nodes && !clipboard_.empty();
    }

    bool SceneManager::hasGaussianClipboard() const {
        return clipboard_kind_ == ClipboardKind::Gaussians && !clipboard_.empty();
    }

    bool SceneManager::copySelectedNodes() {
        std::lock_guard<std::mutex> lock(state_mutex_);
        clipboard_.clear();
        clipboard_kind_ = ClipboardKind::None;

        std::shared_lock slock(selection_.mutex());
        const auto& sel_ids = selection_.selectedNodeIds();
        if (sel_ids.empty()) {
            return false;
        }

        clipboard_.reserve(sel_ids.size());

        for (const auto id : sel_ids) {
            const auto* node = scene_.getNodeById(id);
            if (!node)
                continue;

            ClipboardEntry entry;
            // Clipboard entries are pasted at the scene root; retain their world placement.
            entry.transform = scene_.getWorldTransform(node->id);
            entry.hierarchy = copyNodeHierarchy(node);

            if (node->type == core::NodeType::MESH && node->mesh) {
                entry.mesh = entry.hierarchy->mesh;
            } else if (node->model && node->model->size() > 0) {
                const auto& model = *node->model;
                lfs::core::Tensor keep;
                if (model.has_deleted_mask() &&
                    model.deleted().numel() == static_cast<size_t>(model.size()) &&
                    model.deleted().count_nonzero() > 0) {
                    keep = model.deleted().logical_not();
                    if (keep.count_nonzero() == 0)
                        continue;
                }
                entry.data = keep.is_valid()
                                 ? cloneSplatDataToCpu(lfs::core::extract_by_mask(model, keep))
                                 : cloneSplatDataToCpu(model);
            } else if (!entry.hierarchy || (entry.hierarchy->type != core::NodeType::GROUP && !entry.hierarchy->collision)) {
                continue;
            }

            clipboard_.push_back(std::move(entry));
        }

        if (clipboard_.empty())
            return false;

        clipboard_kind_ = ClipboardKind::Nodes;
        LOG_INFO("Copied {} nodes to clipboard", clipboard_.size());
        return true;
    }

    bool SceneManager::copySelectedGaussians() {
        LOG_TIMER("SceneManager::copySelectedGaussians");
        if (hasEvaluatedSplatEditConflict()) {
            LOG_WARN("{}", LOC("nodes.edit_stored_splats_blocked"));
            return false;
        }
        clipboard_.clear();
        clipboard_kind_ = ClipboardKind::None;

        if (!scene_.hasSelection())
            return false;

        const auto selection = scene_.getSelectionMask();
        if (!selection || !selection->is_valid() || selection->numel() == 0)
            return false;

        if (selection->count_nonzero() == 0)
            return false;

        const auto selected_mask = selection->to(lfs::core::DataType::Bool);

        std::vector<std::unique_ptr<lfs::core::SplatData>> owned_chunks;
        std::vector<std::pair<const lfs::core::SplatData*, glm::mat4>> chunks_with_transforms;

        const auto add_selected_chunk = [&](const lfs::core::SplatData& src,
                                            lfs::core::Tensor mask,
                                            const glm::mat4& world_transform,
                                            const std::optional<bool> antialiased_override = std::nullopt) {
            LOG_TIMER("SceneManager::copySelectedGaussians.prepare_chunk");
            if (mask.numel() != static_cast<size_t>(src.size()))
                return;

            mask = mask.to(src.means_raw().device());
            if (src.has_deleted_mask() && src.deleted().numel() == static_cast<size_t>(src.size())) {
                mask = mask.logical_and(src.deleted().logical_not().to(mask.device()));
            }
            if (mask.count_nonzero() == 0)
                return;

            std::unique_ptr<lfs::core::SplatData> extracted;
            {
                LOG_TIMER("SceneManager::copySelectedGaussians.extract");
                extracted = std::make_unique<lfs::core::SplatData>(
                    lfs::core::extract_by_mask(src, mask));
            }
            if (extracted->size() == 0)
                return;
            if (antialiased_override.has_value()) {
                extracted->set_antialiased(*antialiased_override);
            }

            // Partial extraction drops the LOD tree. Restore the ordinary splat's
            // logit-space opacity before the clipboard loses the RAD encoding.
            if (src.lod_tree && src.lod_tree->lod_opacity_encoded && !extracted->lod_tree)
                extracted->opacity_raw() = extracted->opacity_raw().logit();

            chunks_with_transforms.emplace_back(extracted.get(), world_transform);
            owned_chunks.push_back(std::move(extracted));
        };

        if (scene_.isConsolidated()) {
            const auto* combined = scene_.getCombinedModel();
            const auto transform_indices = scene_.getTransformIndices();
            const auto transforms = scene_.getVisibleNodeTransforms();
            const auto slot_antialiased = scene_.getVisibleNodeAntialiased();
            if (!combined || !transform_indices || !transform_indices->is_valid() ||
                static_cast<size_t>(combined->size()) != selected_mask.numel() ||
                transform_indices->numel() != selected_mask.numel()) {
                return false;
            }

            for (size_t slot = 0; slot < transforms.size(); ++slot) {
                auto slot_mask = selected_mask.logical_and(transform_indices->eq(static_cast<int>(slot)));
                const std::optional<bool> aa = slot < slot_antialiased.size()
                                                   ? std::optional<bool>(slot_antialiased[slot] != 0)
                                                   : std::nullopt;
                add_selected_chunk(*combined, std::move(slot_mask), transforms[slot], aa);
            }
        } else {
            const size_t full_total = scene_.getSelectionGaussianCount();
            if (selected_mask.numel() != full_total)
                return false;

            size_t offset = 0;
            for (const auto* node : scene_.getNodes()) {
                if (!node || node->type != core::NodeType::SPLAT)
                    continue;

                const size_t node_size = node->gaussian_count.load(std::memory_order_acquire);
                const size_t node_end = offset + node_size;
                if (node_end > selected_mask.numel())
                    return false;

                if (node->model && scene_.isNodeEffectivelyVisible(node->id)) {
                    const size_t model_size = static_cast<size_t>(node->model->size());
                    if (model_size == node_size) {
                        add_selected_chunk(
                            *node->model,
                            selected_mask.slice(0, offset, node_end),
                            scene_.getWorldTransform(node->id));
                    } else {
                        LOG_WARN("Skipping Gaussian clipboard copy for '{}': node has {} selection slots but {} model rows",
                                 node->name,
                                 node_size,
                                 model_size);
                    }
                }

                offset = node_end;
            }

            if (offset != full_total)
                return false;
        }

        if (chunks_with_transforms.empty())
            return false;

        if (std::ranges::any_of(owned_chunks, [](const auto& chunk) { return chunk->has_temporal_motion(); })) {
            // Independent sources can have different clip intervals and world
            // transforms. Keep each one in local coordinates for playback.
            std::vector<ClipboardEntry> entries;
            entries.reserve(chunks_with_transforms.size());
            for (const auto& [chunk, transform] : chunks_with_transforms) {
                LOG_TIMER("SceneManager::copySelectedGaussians.copy_to_cpu");
                if (!chunk->lod_tree || !chunk->lod_tree->has_tree()) {
                    entries.push_back({.data = cloneSplatDataToCpu(*chunk), .transform = transform});
                    continue;
                }

                auto leaves = lfs::core::extract_lod_leaves(*chunk);
                if (!leaves) {
                    LOG_WARN("Cannot copy Gaussians from LOD hierarchy: {}", leaves.error().detail());
                    return false;
                }
                if (leaves->size() != 0)
                    entries.push_back({.data = cloneSplatDataToCpu(*leaves), .transform = transform});
            }
            if (entries.empty())
                return false;
            clipboard_ = std::move(entries);
            clipboard_kind_ = ClipboardKind::Gaussians;
            return true;
        }

        const auto& [single_chunk, single_transform] = chunks_with_transforms.front();
        const bool can_copy_single_chunk =
            chunks_with_transforms.size() == 1 && single_transform == glm::mat4{1.0f} &&
            (!single_chunk->lod_tree || !single_chunk->lod_tree->has_tree());

        std::unique_ptr<lfs::core::SplatData> merged;
        const lfs::core::SplatData* clipboard_source = nullptr;
        if (can_copy_single_chunk) {
            clipboard_source = single_chunk;
        } else {
            LOG_TIMER("SceneManager::copySelectedGaussians.merge");
            try {
                merged = lfs::core::Scene::mergeSplatsWithTransforms(chunks_with_transforms);
            } catch (const std::exception& error) {
                LOG_WARN("Failed to copy selected Gaussians: {}", error.what());
                publishSceneOperationToast(error.what(), LFS_SOURCE_SITE_CURRENT());
                return false;
            }
            clipboard_source = merged.get();
        }
        if (!clipboard_source || clipboard_source->size() == 0)
            return false;

        {
            LOG_TIMER("SceneManager::copySelectedGaussians.copy_to_cpu");
            clipboard_.push_back({.data = cloneSplatDataToCpu(*clipboard_source)});
        }
        clipboard_kind_ = ClipboardKind::Gaussians;

        LOG_INFO("Copied {} Gaussians", clipboard_.front().data->size());
        return true;
    }

    bool SceneManager::cutSelectedGaussians() {
        if (!copySelectedGaussians()) {
            return false;
        }

        if (const auto result = deleteSelectedGaussiansWithHistory(); !result) {
            LOG_WARN("Failed to cut selected Gaussians: {}", result.error());
            return false;
        }

        LOG_INFO("Cut selected Gaussians");
        return true;
    }

    std::vector<std::string> SceneManager::pasteGaussians() {
        if (!hasGaussianClipboard())
            return {};

        // Stage every payload before publishing anything to the scene.
        const auto allocator = makeExternalSplatAllocator();
        std::vector<std::unique_ptr<core::SplatData>> payloads;
        payloads.reserve(clipboard_.size());
        for (const auto& entry : clipboard_) {
            auto data = cloneSplatDataToGpu(*entry.data);
            if (allocator) {
                if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*data, allocator); !migrated) {
                    LOG_ERROR("Failed to prepare pasted Gaussians for rendering: {}", migrated.error().format());
                    return {};
                }
            }
            payloads.push_back(std::move(data));
        }

        const auto history_options = sceneGraphCaptureOptions(true, false);
        auto history_before = op::SceneGraphPatchEntry::captureState(*this, {}, history_options);
        std::vector<std::string> names;
        std::vector<core::NodeId> ids;
        names.reserve(payloads.size());
        ids.reserve(payloads.size());

        {
            core::Scene::Transaction txn(scene_);
            // The copied indices refer to the topology before insertion.
            scene_.clearSelection();
            for (size_t i = 0; i < payloads.size(); ++i) {
                auto name = makeUniqueCounterNodeName(scene_, "Selection", clipboard_counter_);
                const auto id = scene_.addSplat(name, std::move(payloads[i]));
                if (id == core::NULL_NODE) {
                    LOG_WARN("Failed to paste Gaussians as '{}'", name);
                    for (const auto& inserted : names)
                        scene_.removeNode(inserted);
                    return {};
                }
                if (clipboard_[i].transform != glm::mat4{1.0f})
                    scene_.setNodeTransform(id, clipboard_[i].transform);
                scene_.markPayloadDiverged(id);
                ids.push_back(id);
                names.push_back(std::move(name));
            }

            if (allocator)
                scene_.setCombinedModelAllocator(allocator);
        }
        selection_.invalidateNodeMask();

        std::vector<core::Uuid> payload_uuids;
        payload_uuids.reserve(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            const auto* node = scene_.getNodeById(ids[i]);
            payload_uuids.push_back(node->uuid);
            const auto count = node->gaussian_count.load(std::memory_order_acquire);
            state::PLYAdded{
                .name = names[i],
                .uuid = node->uuid,
                .node_gaussians = count,
                .total_gaussians = scene_.getTotalGaussianCount(),
                .is_visible = true,
                .parent_name = "",
                .is_group = false,
                .node_type = 0}
                .emit();
            LOG_INFO("Pasted {} Gaussians as '{}'", count, names[i]);
        }

        {
            std::lock_guard lock(state_mutex_);
            if (content_type_ == ContentType::Empty) {
                content_type_ = ContentType::SplatFiles;
            }
        }

        pushSceneGraphHistoryEntry(*this, "Paste", std::move(history_before), names, history_options, payload_uuids);
        return names;
    }

    bool SceneManager::executeMirror(const lfs::core::MirrorAxis axis) {
        if (hasEvaluatedSplatEditConflict()) {
            LOG_WARN("{}", LOC("nodes.edit_stored_splats_blocked"));
            return false;
        }
        if (const auto streamed = streamedSplatEditBlock()) {
            LOG_WARN("{}", *streamed);
            return false;
        }
        std::vector<core::SceneNode*> nodes;
        {
            std::shared_lock slock(selection_.mutex());
            const auto& sel_ids = selection_.selectedNodeIds();
            nodes.reserve(sel_ids.size());
            std::vector<core::NodeId> pending(sel_ids.begin(), sel_ids.end());
            std::unordered_set<core::NodeId> visited;
            while (!pending.empty()) {
                const auto id = pending.back();
                pending.pop_back();
                if (!visited.insert(id).second)
                    continue;
                auto* node = scene_.getNodeById(id);
                if (!node || scene_.isNodeEffectivelyLocked(node->id))
                    continue;
                if (node->type == core::NodeType::SPLAT && node->model) {
                    const auto* parent = scene_.getNodeById(node->parent_id);
                    if (!parent || parent->type != core::NodeType::PLY_SEQUENCE || scene_.isNodeEffectivelyVisible(id))
                        nodes.push_back(node);
                } else if (node->type == core::NodeType::CROPBOX || node->type == core::NodeType::ELLIPSOID ||
                           node->type == core::NodeType::CROP_POLYGON)
                    pending.push_back(node->parent_id);
                else
                    pending.insert(pending.end(), node->children.begin(), node->children.end());
            }
        }

        if (nodes.empty()) {
            LOG_WARN("Mirror: no editable SPLAT nodes selected");
            return false;
        }

        for (const auto* node : nodes) {
            if (node == temporalTrainingModelNode() ||
                (node->model->temporal_time_range && !node->model->has_temporal_motion())) {
                const std::string message = LOC("scene.temporal_operation_unavailable");
                LOG_WARN("Mirror blocked for animated splat '{}': {}", node->name, message);
                publishSceneOperationToast(message, LFS_SOURCE_SITE_CURRENT());
                return false;
            }
        }

        const bool has_selection = scene_.hasSelection();
        struct Target {
            core::SceneNode* node;
            core::Tensor mask;
        };
        std::vector<Target> targets;
        std::vector<core::NodeId> target_ids;
        size_t total_count = 0;
        bool edits_sequence_frame = false;
        for (auto* node : nodes) {
            auto& model = *node->model;
            const auto device = model.means().device();
            core::Tensor mask;
            if (has_selection) {
                const auto slice = scene_.selectionMaskSliceForNode(node->id);
                if (!slice || slice->numel() != model.size())
                    continue;
                mask = slice->ne(0);
                if (mask.device() != device)
                    mask = mask.to(device);
            } else {
                mask = core::Tensor::ones({model.size()}, device, core::DataType::Bool);
            }
            if (model.has_deleted_mask() && model.deleted().numel() == model.size()) {
                auto live = model.deleted().logical_not();
                if (live.device() != device)
                    live = live.to(device);
                mask = mask.logical_and(live);
            }

            const auto count = mask.count_nonzero();
            if (count == 0)
                continue;
            total_count += count;
            targets.push_back({node, std::move(mask)});
            target_ids.push_back(node->id);
            const auto* parent = scene_.getNodeById(node->parent_id);
            edits_sequence_frame |= parent && parent->type == core::NodeType::PLY_SEQUENCE;
        }

        if (targets.empty()) {
            LOG_WARN("Mirror: no live selected gaussians");
            return false;
        }

        // A streamed frame may be evicted between undo and redo. Capture its
        // payload through the same scoped history used by Apply Transform.
        const op::SceneGraphCaptureOptions stream_history_options{
            .mode = op::SceneGraphCaptureMode::FULL,
            .include_selected_nodes = false,
            .include_scene_context = false,
            .scoped_topology = true,
            .preserve_stream_frame_visibility = true,
        };
        std::unique_ptr<MirrorUndoEntry> history;
        op::SceneGraphStateSnapshot before;
        if (edits_sequence_frame) {
            before = op::SceneGraphPatchEntry::captureStateByIds(*this, target_ids, stream_history_options);
        } else {
            history = std::make_unique<MirrorUndoEntry>(scene_);
            for (const auto& target : targets)
                history->captureBefore(*target.node);
        }

        for (const auto& [node, mask] : targets) {
            auto& model = *node->model;
            const auto center = core::compute_selection_center(model, mask);
            core::mirror_gaussians(model, mask, axis, center);
            scene_.markPayloadDiverged(node->id);
        }

        scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
        if (edits_sequence_frame) {
            auto after = op::SceneGraphPatchEntry::captureStateByIds(*this, target_ids, stream_history_options);
            op::undoHistory().push(std::make_unique<op::SceneGraphPatchEntry>(
                *this, "Mirror", std::move(before), std::move(after)));
        } else {
            op::undoHistory().push(std::move(history));
        }

        static constexpr const char* AXIS_NAMES[] = {"X", "Y", "Z"};
        LOG_INFO("Mirrored {} gaussians ({} nodes) along {} axis", total_count, targets.size(),
                 AXIS_NAMES[static_cast<int>(axis)]);
        return true;
    }

    std::vector<std::string> SceneManager::pasteNodes() {
        std::vector<std::string> pasted_names;
        if (!hasClipboard()) {
            return pasted_names;
        }

        const auto history_options = sceneGraphCaptureOptions(true, false);
        auto history_before = op::SceneGraphPatchEntry::captureState(*this, {}, history_options);

        pasted_names.reserve(clipboard_.size());
        std::vector<core::Uuid> pasted_payload_uuids;
        core::Scene::Transaction txn(scene_);

        for (const auto& entry : clipboard_) {
            std::string name;
            core::NodeId pasted_id = core::NULL_NODE;
            if (entry.hierarchy && entry.hierarchy->type == core::NodeType::GROUP) {
                name = makeUniqueCounterNodeName(scene_, "Pasted", clipboard_counter_);
                pasted_id = scene_.addGroup(name);
                if (pasted_id != core::NULL_NODE) {
                    std::function<void(const ClipboardEntry::HierarchyNode&, core::NodeId)> paste_hierarchy =
                        [&](const ClipboardEntry::HierarchyNode& source, const core::NodeId parent_id) {
                            for (const auto& child : source.children) {
                                const std::string child_name = makeUniqueNodeName(
                                    scene_, child.name.empty() ? "Pasted" : child.name);
                                core::NodeId child_id = core::NULL_NODE;
                                if (child.type == core::NodeType::GROUP) {
                                    child_id = scene_.addGroup(child_name, parent_id);
                                } else if (child.collision) {
                                    child_id = scene_.addCollision(child_name, child.collision, parent_id);
                                } else if (child.type == core::NodeType::SPLAT && child.data) {
                                    auto paste_data = cloneSplatDataToGpu(*child.data);
                                    child_id = scene_.addSplat(child_name, std::move(paste_data), parent_id);
                                } else if (child.type == core::NodeType::MESH && child.mesh) {
                                    child_id = scene_.addMesh(child_name, cloneMeshData(*child.mesh), parent_id);
                                } else if (child.type == core::NodeType::CROPBOX && child.cropbox) {
                                    child_id = scene_.addCropBox(child_name, parent_id);
                                    if (auto* pasted_cropbox = scene_.getCropBoxData(child_id))
                                        *pasted_cropbox = *child.cropbox;
                                } else if (child.type == core::NodeType::ELLIPSOID && child.ellipsoid) {
                                    child_id = scene_.addEllipsoid(child_name, parent_id);
                                    if (auto* pasted_ellipsoid = scene_.getEllipsoidData(child_id))
                                        *pasted_ellipsoid = *child.ellipsoid;
                                }
                                if (child_id == core::NULL_NODE)
                                    continue;
                                if (auto* pasted_child = scene_.getNodeById(child_id)) {
                                    pasted_child->point_cloud_source = child.point_cloud_source;
                                    pasted_child->local_transform.setQuiet(child.local_transform);
                                    pasted_child->visible.setQuiet(child.visible);
                                    pasted_child->locked.setQuiet(child.locked);
                                    pasted_child->transform_dirty = true;
                                }
                                paste_hierarchy(child, child_id);
                            }
                        };
                    const auto* pasted_group = scene_.getNodeById(pasted_id);
                    if (pasted_group) {
                        auto* mutable_group = scene_.getMutableNode(pasted_group->name);
                        mutable_group->local_transform.setQuiet(entry.transform);
                        mutable_group->visible.setQuiet(entry.hierarchy->visible);
                        mutable_group->locked.setQuiet(entry.hierarchy->locked);
                        mutable_group->transform_dirty = true;
                    }
                    paste_hierarchy(*entry.hierarchy, pasted_id);
                }
            } else if (entry.hierarchy && entry.hierarchy->collision) {
                name = makeUniqueCounterNodeName(scene_, "Pasted", clipboard_counter_);
                pasted_id = scene_.addCollision(name, entry.hierarchy->collision);
            } else if (entry.mesh) {
                name = makeUniqueCounterNodeName(scene_, "Pasted", clipboard_counter_);
                pasted_id = scene_.addMesh(name, cloneMeshData(*entry.mesh));
            } else if (entry.data && entry.data->size() > 0) {
                name = makeUniqueCounterNodeName(scene_, "Pasted", clipboard_counter_);
                auto paste_data = cloneSplatDataToGpu(*entry.data);

                if (auto allocator = makeExternalSplatAllocator()) {
                    if (auto migrated = lfs::io::migrateSplatTensorsToAllocator(*paste_data, allocator);
                        !migrated) {
                        LOG_ERROR("Failed to prepare pasted node '{}' for rendering: {}",
                                  name,
                                  migrated.error().format());
                        continue;
                    }
                    scene_.setCombinedModelAllocator(std::move(allocator));
                }

                pasted_id = scene_.addSplat(name, std::move(paste_data));
                scene_.markPayloadDiverged(pasted_id);
            } else {
                continue;
            }
            if (pasted_id == core::NULL_NODE) {
                LOG_WARN("Failed to paste node as '{}'", name);
                continue;
            }

            selection_.invalidateNodeMask();

            static constexpr glm::mat4 IDENTITY{1.0f};
            const auto* pasted_node = scene_.getNodeById(pasted_id);
            if (!pasted_node) {
                continue;
            }
            const std::string pasted_name = pasted_node->name;
            if (entry.transform != IDENTITY) {
                auto* mutable_pasted_node = scene_.getMutableNode(pasted_name);
                mutable_pasted_node->local_transform.setQuiet(entry.transform);
                mutable_pasted_node->transform_dirty = true;
            }

            if (entry.hierarchy) {
                if (auto* mutable_node = scene_.getMutableNode(pasted_name))
                    mutable_node->point_cloud_source = entry.hierarchy->point_cloud_source;
                pasteNodeHierarchy(*entry.hierarchy, pasted_node->id);
            }

            state::PLYAdded{
                .name = pasted_name,
                .uuid = pasted_node->uuid,
                .node_gaussians = pasted_node->gaussian_count.load(std::memory_order_acquire),
                .total_gaussians = scene_.getTotalGaussianCount(),
                .is_visible = true,
                .parent_name = "",
                .is_group = false,
                .node_type = 0}
                .emit();

            if (pasted_node->type == core::NodeType::SPLAT) {
                const core::NodeId cropbox_id = scene_.getCropBoxForSplat(pasted_node->id);
                if (cropbox_id != core::NULL_NODE) {
                    if (const auto* cropbox_node = scene_.getNodeById(cropbox_id)) {
                        state::PLYAdded{
                            .name = cropbox_node->name,
                            .uuid = cropbox_node->uuid,
                            .node_gaussians = 0,
                            .total_gaussians = scene_.getTotalGaussianCount(),
                            .is_visible = true,
                            .parent_name = pasted_name,
                            .is_group = false,
                            .node_type = 2}
                            .emit();
                    }
                }
            }

            collectSubtreeUuids(scene_, pasted_id, pasted_payload_uuids);
            pasted_names.push_back(pasted_name);
        }

        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            if (content_type_ == ContentType::Empty && !pasted_names.empty()) {
                content_type_ = ContentType::SplatFiles;
            }
        }

        LOG_DEBUG("Pasted {} nodes", pasted_names.size());
        if (!pasted_names.empty()) {
            clearSelection();
            scene_.invalidateTransformCache();
            pushSceneGraphHistoryEntry(*this, "Paste", std::move(history_before), pasted_names, history_options,
                                       pasted_payload_uuids);
        }
        return pasted_names;
    }

    void SceneManager::setAppearanceModel(std::unique_ptr<AppearanceTensorModel> model) {
        clearAppearanceModel();
        appearance_tensor_model_ = std::move(model);
    }

#if LFS_BUILD_TRAINER
    void SceneManager::setAppearanceModel(std::unique_ptr<lfs::training::PPISP> ppisp) {
        // Construct the default controller where its type is complete, rather
        // than in every translation unit that includes scene_manager.hpp.
        setAppearanceModel(std::move(ppisp), nullptr, false);
    }

    void SceneManager::setAppearanceModel(std::unique_ptr<lfs::training::PPISP> ppisp,
                                          std::unique_ptr<lfs::training::PPISPControllerPool> controller,
                                          const bool training_viewport) {
        clearAppearanceModel();
        appearance_training_viewport_ = training_viewport;
        appearance_ppisp_ = std::move(ppisp);
        appearance_controller_pool_ = std::move(controller);
    }
#endif

    void SceneManager::clearAppearanceModel() {
#if LFS_BUILD_TRAINER
        appearance_training_viewport_ = false;
        appearance_ppisp_.reset();
        appearance_controller_pool_.reset();
#endif
        appearance_tensor_model_.reset();
    }

    // --- Selection service and gaussian-level selection operations ---

    bool SceneManager::hasEvaluatedSplatEditConflict() const {
        return std::ranges::any_of(scene_.getNodes(), [&](const core::SceneNode* node) {
            return node && node->evaluated_model &&
                   scene_.isNodeEffectivelyVisible(node->id);
        });
    }

    std::optional<std::string> SceneManager::streamedSplatEditBlock() const {
        for (const auto* node : scene_.getNodes())
            if (node && node->model_streamed && scene_.isNodeEffectivelyVisible(node->id))
                return std::format("'{}' is a streamed model and cannot be edited.", node->name);
        return std::nullopt;
    }

    void SceneManager::initSelectionService() {
        if (selection_service_)
            return;
        auto* rm = services().renderingOrNull();
        if (!rm)
            return;
        selection_service_ = std::make_unique<SelectionService>(this, rm);
        python::set_selection_service(selection_service_.get());
    }

    std::expected<SceneManager::GaussianDeletionPlan, std::string> SceneManager::buildSelectedGaussianDeletionPlan() {
        if (hasEvaluatedSplatEditConflict())
            return std::unexpected(LOC("nodes.edit_stored_splats_blocked"));
        if (auto streamed = streamedSplatEditBlock())
            return std::unexpected(std::move(*streamed));
        const bool crop_volume_node_selected = [&] {
            std::shared_lock slock(selection_.mutex());
            for (const auto node_id : selection_.selectedNodeIds()) {
                const auto* node = scene_.getNodeById(node_id);
                if (node && (node->type == core::NodeType::CROPBOX || node->type == core::NodeType::ELLIPSOID ||
                             node->type == core::NodeType::CROP_POLYGON)) {
                    return true;
                }
            }
            return false;
        }();
        auto selection = scene_.getSelectionMask();
        if (!selection || !selection->is_valid()) {
            if (crop_volume_node_selected) {
                return std::unexpected("Use the Crop toolbar Delete action to remove selected crop volumes");
            }
            return std::unexpected("Nothing selected");
        }

        if (selection->count_nonzero() == 0) {
            if (crop_volume_node_selected) {
                return std::unexpected("Use the Crop toolbar Delete action to remove selected crop volumes");
            }
            return std::unexpected("Nothing selected");
        }

        GaussianDeletionPlan plan;
        plan.selection_mask = selection->to(lfs::core::DataType::Bool);
        if (scene_.isConsolidated()) {
            auto* combined = const_cast<core::SplatData*>(scene_.getCombinedModel());
            if (!combined) {
                return std::unexpected("No visible nodes");
            }
            if (!plan.selection_mask.is_valid() || plan.selection_mask.ndim() != 1 ||
                plan.selection_mask.dtype() != core::DataType::Bool ||
                static_cast<size_t>(plan.selection_mask.numel()) != static_cast<size_t>(combined->size())) {
                return std::unexpected("Selection size mismatch");
            }
            if (combined->has_deleted_mask() &&
                combined->deleted().numel() == static_cast<size_t>(combined->size())) {
                plan.selection_mask = plan.selection_mask.logical_and(
                    combined->deleted().logical_not().to(plan.selection_mask.device()));
                if (plan.selection_mask.count_nonzero() == 0) {
                    return std::unexpected("Nothing selected");
                }
            }

            plan.consolidated = true;
            plan.any_visible_node = true;
        } else {
            const size_t full_total = scene_.getSelectionGaussianCount();
            if (static_cast<size_t>(plan.selection_mask.numel()) != full_total) {
                return std::unexpected("Selection size mismatch");
            }

            size_t offset = 0;
            for (const auto* node : scene_.getNodes()) {
                if (!node || node->type != core::NodeType::SPLAT || !node->model) {
                    continue;
                }

                const size_t node_size = static_cast<size_t>(node->model->size());
                if (node_size == 0) {
                    continue;
                }

                const size_t node_end = offset + node_size;
                if (!scene_.isNodeEffectivelyVisible(node->id)) {
                    offset = node_end;
                    continue;
                }
                plan.any_visible_node = true;

                auto* mutable_node = scene_.getMutableNode(node->name);
                if (!mutable_node || !mutable_node->model) {
                    return std::unexpected(std::format("Visible node '{}' is missing a mutable model", node->name));
                }

                if (mutable_node->model->has_deleted_mask() &&
                    mutable_node->model->deleted().numel() == node_size) {
                    auto slice = plan.selection_mask.slice(0, offset, node_end);
                    slice = slice.logical_and(mutable_node->model->deleted().logical_not().to(slice.device()));
                    plan.selection_mask.slice(0, offset, node_end).copy_from(slice);
                }

                const size_t selected_count = plan.selection_mask.slice(0, offset, node_end).count_nonzero();
                // A fully erased sequence frame must retain its playback slot and UUID.
                const auto* parent = scene_.getNodeById(node->parent_id);
                if (selected_count == node_size && !(parent && parent->type == core::NodeType::PLY_SEQUENCE)) {
                    plan.removed_node_names.push_back(node->name);
                } else if (selected_count > 0) {
                    plan.partial_slices.push_back(GaussianDeletionSlice{
                        .node_name = node->name,
                        .begin = offset,
                        .end = node_end,
                    });
                }
                offset = node_end;
            }

            if (!plan.any_visible_node) {
                return std::unexpected("No visible nodes");
            }
            if (offset != full_total) {
                return std::unexpected("Selection size mismatch");
            }
        }

        if (plan.selection_mask.count_nonzero() == 0) {
            return std::unexpected("Nothing selected");
        }

        return plan;
    }

    std::expected<void, std::string> SceneManager::applySelectedGaussianDeletionPlan(
        const GaussianDeletionPlan& plan) {
        struct PreparedPartialDeletion {
            core::Uuid uuid;
            core::Tensor mask;
            bool had_deleted_mask = false;
            core::Tensor previous_deleted_mask;
            bool payload_diverged = false;
            bool point_cloud_source = false;
        };

        std::vector<std::pair<core::NodeId, TrainingRemovalImpact>> removed_node_impacts;
        std::vector<PreparedPartialDeletion> prepared_partial_deletions;
        std::optional<core::Tensor> prepared_consolidated_mask;

        if (plan.consolidated) {
            auto* combined = const_cast<core::SplatData*>(scene_.getCombinedModel());
            if (!combined) {
                return std::unexpected("No visible nodes");
            }
            if (!plan.selection_mask.is_valid() || plan.selection_mask.ndim() != 1 ||
                plan.selection_mask.dtype() != core::DataType::Bool ||
                static_cast<size_t>(plan.selection_mask.numel()) != static_cast<size_t>(combined->size())) {
                return std::unexpected("Selection size mismatch");
            }
            for (const auto* node : scene_.getNodes()) {
                if (node && node->type == core::NodeType::SPLAT &&
                    scene_.isNodeEffectivelyVisible(node->id) && scene_.isNodeEffectivelyLocked(node->id)) {
                    return std::unexpected(std::format("Cannot delete '{}': node is locked", node->name));
                }
            }
            try {
                auto mask = plan.selection_mask;
                const auto model_device = combined->means_raw().device();
                if (mask.device() != model_device) {
                    mask = mask.to(model_device);
                }
                prepared_consolidated_mask = std::move(mask);
            } catch (const std::exception& error) {
                return std::unexpected(
                    std::format("Cannot prepare consolidated soft-delete mask: {}", error.what()));
            } catch (...) {
                return std::unexpected("Cannot prepare consolidated soft-delete mask: unknown exception");
            }
        } else {
            removed_node_impacts.reserve(plan.removed_node_names.size());
            for (const auto& node_name : plan.removed_node_names) {
                const core::NodeId id = scene_.getNodeIdByName(node_name);
                if (id == core::NULL_NODE) {
                    continue;
                }
                if (scene_.isNodeEffectivelyLocked(id)) {
                    return std::unexpected(std::format("Cannot delete '{}': node is locked", node_name));
                }
                const auto impact = classifyTrainingRemovalImpact(id);
                if (const auto result = validateNodeRemoval(id, impact); !result) {
                    return result;
                }
                removed_node_impacts.emplace_back(id, impact);
            }

            for (const auto& slice : plan.partial_slices) {
                auto* node = scene_.getMutableNode(slice.node_name);
                if (!node || !node->model) {
                    return std::unexpected(std::format("Visible node '{}' is missing a mutable model", slice.node_name));
                }
            }

            prepared_partial_deletions.reserve(plan.partial_slices.size());
            for (const auto& slice : plan.partial_slices) {
                auto* node = scene_.getMutableNode(slice.node_name);
                if (!node || !node->model) {
                    return std::unexpected(std::format("Visible node '{}' is missing a mutable model", slice.node_name));
                }
                if (scene_.isNodeEffectivelyLocked(node->id)) {
                    return std::unexpected(std::format("Cannot delete '{}': node is locked", node->name));
                }

                const auto& means = node->model->means_raw();
                if (!means.is_valid() || means.ndim() == 0) {
                    return std::unexpected(std::format("Visible node '{}' has an invalid model", node->name));
                }
                const size_t model_size = static_cast<size_t>(node->model->size());
                if (slice.end < slice.begin || slice.end - slice.begin != model_size ||
                    !plan.selection_mask.is_valid() || plan.selection_mask.ndim() != 1 ||
                    slice.end > static_cast<size_t>(plan.selection_mask.numel())) {
                    return std::unexpected(std::format("Selection size mismatch for node '{}'", node->name));
                }
                if (node->model->has_deleted_mask() &&
                    (node->model->deleted().ndim() != 1 ||
                     static_cast<size_t>(node->model->deleted().numel()) != model_size)) {
                    return std::unexpected(std::format("Deleted mask size mismatch for node '{}'", node->name));
                }
                const auto model_device = means.device();
                if (node->model->has_deleted_mask() &&
                    node->model->deleted().device() != model_device) {
                    return std::unexpected(
                        std::format("Deleted mask device mismatch for node '{}'", node->name));
                }

                try {
                    auto mask = plan.selection_mask.slice(0, slice.begin, slice.end);
                    if (mask.device() != model_device) {
                        mask = mask.to(model_device);
                    }
                    prepared_partial_deletions.push_back(PreparedPartialDeletion{
                        .uuid = node->uuid,
                        .mask = std::move(mask),
                        .had_deleted_mask = node->model->has_deleted_mask(),
                        .previous_deleted_mask = node->model->has_deleted_mask()
                                                     ? node->model->deleted().clone()
                                                     : core::Tensor{},
                        .payload_diverged = node->payload_diverged,
                        .point_cloud_source = node->point_cloud_source,
                    });
                } catch (const std::exception& error) {
                    return std::unexpected(
                        std::format("Cannot prepare soft-delete for '{}': {}", node->name, error.what()));
                } catch (...) {
                    return std::unexpected(
                        std::format("Cannot prepare soft-delete for '{}': unknown exception", node->name));
                }
            }
        }

        const auto rollback_partial_deletions = [&] {
            for (const auto& prepared : prepared_partial_deletions) {
                auto* node = scene_.getNodeByUuid(prepared.uuid);
                if (!node || !node->model) {
                    continue;
                }
                if (prepared.had_deleted_mask) {
                    node->model->deleted() = prepared.previous_deleted_mask.clone();
                    node->model->notify_deleted_mask_changed();
                    node->model->refresh_deleted_count();
                } else {
                    node->model->clear_deleted();
                }
                node->payload_diverged = prepared.payload_diverged;
                node->point_cloud_source = prepared.point_cloud_source;
            }
        };

        try {
            if (plan.consolidated) {
                auto* combined = const_cast<core::SplatData*>(scene_.getCombinedModel());
                if (!combined) {
                    return std::unexpected("Consolidated soft-delete requires a combined model");
                }
                assert(prepared_consolidated_mask);
                if (!combined->soft_delete(*prepared_consolidated_mask).is_valid()) {
                    throw std::runtime_error("soft-delete rejected the prepared mask");
                }
                for (const auto* node : scene_.getNodes()) {
                    if (node && node->type == core::NodeType::SPLAT && node->model &&
                        scene_.isNodeEffectivelyVisible(node->id)) {
                        scene_.markPayloadDiverged(node->id);
                    }
                }
            } else {
                for (const auto& prepared : prepared_partial_deletions) {
                    auto* node = scene_.getNodeByUuid(prepared.uuid);
                    if (!node || !node->model) {
                        throw std::runtime_error("a target node disappeared during soft-delete");
                    }
                    if (!node->model->soft_delete(prepared.mask).is_valid()) {
                        throw std::runtime_error("soft-delete rejected the prepared mask");
                    }
                    scene_.markPayloadDiverged(node->id);
                }

                const bool removes_cameras = std::ranges::any_of(removed_node_impacts, [&](const auto& removed) {
                    return subtreeHasCamera(scene_, removed.first);
                });
                BatchNodeRemovalResult removal;
                for (const auto& [id, impact] : removed_node_impacts) {
                    removal = removeNodeImpl(id, false, HistoryMode::Skip, impact);
                    if (!removal)
                        break;
                }
                if (removes_cameras)
                    pruneMasksOfRemovedCameras();
                if (!removal) {
                    rollback_partial_deletions();
                    return removal;
                }
            }
        } catch (const std::exception& error) {
            // A failed rollback leaves some Gaussians deleted.
            try {
                rollback_partial_deletions();
            } catch (const std::exception& rollback_error) {
                scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
                return std::unexpected(std::format(
                    "Failed to soft-delete selected Gaussians: {}; rollback failed: {}",
                    error.what(),
                    rollback_error.what()));
            } catch (...) {
                scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
                return std::unexpected(std::format(
                    "Failed to soft-delete selected Gaussians: {}; rollback failed with unknown exception",
                    error.what()));
            }
            return std::unexpected(std::format("Failed to soft-delete selected Gaussians: {}", error.what()));
        } catch (...) {
            try {
                rollback_partial_deletions();
            } catch (...) {
                scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);
                return std::unexpected(
                    "Failed to soft-delete selected Gaussians: unknown exception; rollback failed");
            }
            return std::unexpected("Failed to soft-delete selected Gaussians: unknown exception");
        }

        scene_.clearSelection();
        scene_.notifyMutation(core::Scene::MutationType::MODEL_CHANGED);

        if (selection_service_)
            selection_service_->suppressPassiveHoverPreview();
        if (auto* rm = services().renderingOrNull()) {
            rm->clearCursorPreviewState();
            rm->clearPreviewSelection();
            rm->markDirty(DirtyFlag::SPLATS | DirtyFlag::SELECTION, lfs::vis::FrameReason::SceneChange);
        }

        return {};
    }

    std::expected<void, std::string> SceneManager::softDeleteSelectedGaussians() {
        try {
            auto plan = buildSelectedGaussianDeletionPlan();
            if (!plan) {
                return std::unexpected(plan.error());
            }
            return applySelectedGaussianDeletionPlan(*plan);
        } catch (const std::exception& error) {
            return std::unexpected(std::format("Failed to soft-delete selected Gaussians: {}", error.what()));
        } catch (...) {
            return std::unexpected("Failed to soft-delete selected Gaussians: unknown exception");
        }
    }

    std::expected<void, std::string> SceneManager::deleteSelectedGaussiansWithHistory() {
        auto plan = buildSelectedGaussianDeletionPlan();
        if (!plan) {
            return std::unexpected(plan.error());
        }

        auto history_options = sceneGraphCaptureOptions(true, true);
        std::optional<op::SceneGraphStateSnapshot> graph_before;
        if (!plan->removed_node_names.empty()) {
            std::vector<core::Uuid> payload_uuids;
            std::vector<core::Uuid> target_uuids;
            for (const auto& name : plan->removed_node_names) {
                const core::NodeId id = scene_.getNodeIdByName(name);
                if (id == core::NULL_NODE)
                    continue;
                if (scene_.isNodeEffectivelyLocked(id)) {
                    return std::unexpected(std::format("Cannot delete '{}': node is locked", name));
                }
                const auto impact = classifyTrainingRemovalImpact(id);
                if (const auto result = validateNodeRemoval(id, impact); !result) {
                    return result;
                }
                if (const auto* node = scene_.getNodeById(id)) {
                    target_uuids.push_back(node->uuid);
                }
                collectSubtreeUuids(scene_, id, payload_uuids);
            }
            if (auto* gui = services().guiOrNull(); payload_uuids.size() == scene_.getNodeCount() && gui) {
                const uint64_t expected_selection_gen = scene_.selectionGeneration();
                auto expected_payload_uuids = payload_uuids;
                std::ranges::sort(expected_payload_uuids, {}, &core::Uuid::bytes);
                if (gui->asyncTasks().deferSceneReplacement([this, target_uuids = std::move(target_uuids),
                                                             expected_payload_uuids = std::move(expected_payload_uuids),
                                                             expected_selection_gen] {
                        if (scene_.selectionGeneration() != expected_selection_gen)
                            return;
                        auto live_plan = buildSelectedGaussianDeletionPlan();
                        if (!live_plan || live_plan->removed_node_names.size() != target_uuids.size())
                            return;
                        std::vector<core::Uuid> live_uuids;
                        live_uuids.reserve(live_plan->removed_node_names.size());
                        std::vector<core::Uuid> live_payload_uuids;
                        live_payload_uuids.reserve(expected_payload_uuids.size());
                        for (const auto& name : live_plan->removed_node_names) {
                            const core::NodeId id = scene_.getNodeIdByName(name);
                            const auto* node = id != core::NULL_NODE ? scene_.getNodeById(id) : nullptr;
                            if (!node)
                                return;
                            live_uuids.push_back(node->uuid);
                            collectSubtreeUuids(scene_, id, live_payload_uuids);
                        }
                        if (live_uuids != target_uuids)
                            return;
                        std::ranges::sort(live_payload_uuids, {}, &core::Uuid::bytes);
                        if (live_payload_uuids != expected_payload_uuids)
                            return;
                        if (const auto result = deleteSelectedGaussiansWithHistory(); !result)
                            LOG_ERROR("Deferred Gaussian deletion failed: {}", result.error());
                    })) {
                    return {};
                }
            }
            history_options.payload_uuids = std::move(payload_uuids);
            graph_before = op::SceneGraphPatchEntry::captureState(*this, plan->removed_node_names, history_options);
        }

        op::TransactionGuard transaction("edit.delete");
        auto entry = std::make_unique<op::SceneSnapshot>(*this, "edit.delete");
        entry->captureTopology();
        entry->captureSelection();

        {
            struct ScopedUndoableClear {
                bool& flag;
                bool previous;
                ScopedUndoableClear(bool& target, const bool active) : flag(target), previous(target) {
                    if (active)
                        flag = true;
                }
                ~ScopedUndoableClear() { flag = previous; }
            } undoable_clear_guard(undoable_scene_clear_in_progress_, graph_before.has_value());
            if (const auto result = applySelectedGaussianDeletionPlan(*plan); !result) {
                return result;
            }
        }

        if (graph_before && !plan->consolidated && plan->partial_slices.empty()) {
            pushSceneGraphHistoryEntry(*this,
                                       "Delete Node",
                                       std::move(*graph_before),
                                       {},
                                       history_options);
            transaction.commit();
            return {};
        }

        entry->captureAfter();
        op::pushSceneSnapshotIfChanged(std::move(entry));
        if (graph_before) {
            pushSceneGraphHistoryEntry(*this,
                                       "Delete Node",
                                       std::move(*graph_before),
                                       {},
                                       history_options);
        }
        transaction.commit();
        return {};
    }

    void SceneManager::deleteSelectedGaussians() {
        if (const auto result = deleteSelectedGaussiansWithHistory(); !result) {
            LOG_WARN("Failed to delete selected Gaussians: {}", result.error());
            return;
        }

        LOG_INFO("Deleted selected Gaussians");
    }

    void SceneManager::invertSelection() {
        auto* rendering_manager = services().renderingOrNull();
        if (selection_service_ && rendering_manager) {
            (void)selection_service_->invertFiltered();
            return;
        }

        const size_t total = scene_.getSelectionGaussianCount();
        if (total == 0)
            return;

        auto entry = std::make_unique<op::SceneSnapshot>(*this, "select.invert");
        entry->setSelectionChangeHint(true, true);
        entry->captureSelection();

        const uint8_t group_id = scene_.getActiveSelectionGroup() != 0 ? scene_.getActiveSelectionGroup() : 1;
        const auto old_mask = scene_.getSelectionMask();

        lfs::core::Tensor new_mask;
        if (old_mask && old_mask->is_valid() && old_mask->numel() == total) {
            // Scene selection masks store selection group ids (uint8). Invert only the active group while
            // preserving membership in other groups.
            //
            // The previous implementation used `ones - old_mask`, which breaks once ids exceed 1.
            const auto old_u8 = old_mask->cuda().to(lfs::core::DataType::UInt8);
            const auto active = old_u8.eq(group_id);
            const auto other_selected = old_u8.gt(0.0f).logical_and(active.logical_not());
            const auto inverted_active = active.logical_xor(other_selected.logical_not());

            const auto group_tensor = lfs::core::Tensor::full(
                {total}, static_cast<float>(group_id), lfs::core::Device::GPU, lfs::core::DataType::UInt8);
            const auto zeros = lfs::core::Tensor::zeros({total}, lfs::core::Device::GPU, lfs::core::DataType::UInt8);
            const auto active_values = group_tensor.where(inverted_active, zeros);
            new_mask = old_u8.where(other_selected, active_values);
        } else {
            // No active selection -> invert becomes select-all (into the active selection group).
            new_mask = lfs::core::Tensor::full(
                {total}, static_cast<float>(group_id), lfs::core::Device::GPU, lfs::core::DataType::UInt8);
        }

        scene_.setSelectionMask(std::make_shared<lfs::core::Tensor>(std::move(new_mask)));

        entry->captureAfter();
        op::pushSceneSnapshotIfChanged(std::move(entry));

        if (auto* rm = services().renderingOrNull())
            rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

    void SceneManager::deselectAllGaussians() {
        if (!scene_.hasSelection())
            return;

        auto entry = std::make_unique<op::SceneSnapshot>(*this, "select.none");
        entry->setSelectionChangeHint(true, true);
        entry->captureSelection();

        scene_.clearUnlockedSelection();

        entry->captureAfter();
        op::pushSceneSnapshotIfChanged(std::move(entry));

        if (auto* rm = services().renderingOrNull())
            rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

    void SceneManager::selectAllGaussians() {
        auto* editor = services().editorOrNull();
        const auto tool = editor ? editor->getActiveTool() : ToolType::None;
        const bool is_selection_tool = (tool == ToolType::Selection);
        auto* rendering_manager = services().renderingOrNull();

        if (is_selection_tool && selection_service_ && rendering_manager) {
            (void)selection_service_->selectAllFiltered();
            return;
        }

        if (is_selection_tool) {
            const auto* const model = getModelForRendering();
            const size_t visible_total = model ? static_cast<size_t>(model->size()) : scene_.getTotalGaussianCount();
            const size_t full_total = scene_.getSelectionGaussianCount();
            if (visible_total == 0 || full_total == 0)
                return;

            const auto& selected_name = getSelectedNodeName();
            if (selected_name.empty())
                return;

            const int node_index = scene_.getVisibleNodeIndex(selected_name);
            if (node_index < 0)
                return;

            const auto transform_indices = scene_.getTransformIndices();
            if (!transform_indices || transform_indices->numel() != visible_total)
                return;

            auto entry = std::make_unique<op::SceneSnapshot>(*this, "select.all");
            entry->setSelectionChangeHint(true, true);
            entry->captureSelection();

            const auto group_id = scene_.getActiveSelectionGroup() != 0 ? scene_.getActiveSelectionGroup() : 1;
            const auto visible_bool = transform_indices->eq(node_index);
            const auto visible_values = visible_bool.to(lfs::core::DataType::UInt8) *
                                        lfs::core::Tensor::full(
                                            {visible_total}, static_cast<float>(group_id),
                                            lfs::core::Device::GPU, lfs::core::DataType::UInt8);
            lfs::core::Tensor full_mask;
            const auto visible_indices = scene_.getVisibleSelectionIndices();
            if (visible_values.numel() == full_total && !visible_indices) {
                full_mask = visible_values;
            } else if (visible_indices && visible_indices->is_valid() &&
                       visible_indices->numel() == visible_values.numel()) {
                full_mask = lfs::core::Tensor::zeros(
                    {full_total}, lfs::core::Device::GPU, lfs::core::DataType::UInt8);
                full_mask.index_copy_(0, *visible_indices, visible_values);
            } else {
                return;
            }
            auto new_mask = std::make_shared<lfs::core::Tensor>(std::move(full_mask));
            scene_.setSelectionMask(new_mask);

            entry->captureAfter();
            op::pushSceneSnapshotIfChanged(std::move(entry));
        } else {
            const auto nodes = scene_.getNodes();
            std::vector<std::string> splat_names;
            splat_names.reserve(nodes.size());
            for (const auto* node : nodes) {
                if (node->type == core::NodeType::SPLAT)
                    splat_names.push_back(node->name);
            }
            if (!splat_names.empty())
                selectNodes(splat_names);
        }

        if (rendering_manager)
            rendering_manager->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

    void SceneManager::copySelectionToClipboard() {
        auto* editor = services().editorOrNull();
        const auto tool = editor ? editor->getActiveTool() : ToolType::None;
        const bool is_selection_tool = (tool == ToolType::Selection);

        if (is_selection_tool && scene_.hasSelection()) {
            copySelectedGaussians();
        } else {
            copySelectedNodes();
        }
    }

    void SceneManager::pasteSelectionFromClipboard() {
        if (auto* rm = services().renderingOrNull()) {
            rm->clearSelectionPreviews();
        }

        std::vector<std::string> pasted;
        switch (clipboard_kind_) {
        case ClipboardKind::Gaussians:
            pasted = pasteGaussians();
            break;
        case ClipboardKind::Nodes:
            pasted = pasteNodes();
            break;
        case ClipboardKind::None:
            break;
        }
        if (pasted.empty())
            return;

        scene_.resetSelectionState();

        clearSelection();
        for (const auto& name : pasted)
            addToSelection(name);

        if (auto* rm = services().renderingOrNull())
            rm->markDirty(DirtyFlag::SPLATS | DirtyFlag::SELECTION, lfs::vis::FrameReason::SceneChange);
    }

    SelectionResult SceneManager::selectBrush(float x, float y, float radius, const std::string& mode, const int camera_index) {
        if (!selection_service_)
            return {false, 0, "Selection service not initialized"};

        const SelectionMode sel_mode = selectionModeFromString(mode);

        return selection_service_->selectBrush(x, y, radius, sel_mode, camera_index);
    }

    SelectionResult SceneManager::selectRect(float x0, float y0, float x1, float y1, const std::string& mode,
                                             const int camera_index) {
        if (!selection_service_)
            return {false, 0, "Selection service not initialized"};

        const SelectionMode sel_mode = selectionModeFromString(mode);

        return selection_service_->selectRect(x0, y0, x1, y1, sel_mode, camera_index);
    }

    SelectionResult SceneManager::selectPolygon(const std::vector<glm::vec2>& points, const std::string& mode,
                                                const int camera_index) {
        if (!selection_service_ || points.size() < 3)
            return {false, 0, "Polygon requires at least 3 vertices"};

        const SelectionMode sel_mode = selectionModeFromString(mode);

        std::vector<glm::vec2> closed = points;
        if (closed.size() >= 3 && closed.front() != closed.back()) {
            closed.push_back(closed.front());
        }
        return selection_service_->selectPolygon(closed, sel_mode, camera_index);
    }

    SelectionResult SceneManager::selectLasso(const std::vector<glm::vec2>& points, const std::string& mode,
                                              const int camera_index) {
        if (!selection_service_ || points.size() < 3)
            return {false, 0, "Lasso requires at least 3 vertices"};

        const SelectionMode sel_mode = selectionModeFromString(mode);

        return selection_service_->selectLasso(points, sel_mode, camera_index);
    }

    SelectionResult SceneManager::selectRing(const float x, const float y, const std::string& mode, const int camera_index) {
        if (!selection_service_)
            return {false, 0, "Selection service not initialized"};

        const SelectionMode sel_mode = selectionModeFromString(mode);

        return selection_service_->selectRing(x, y, sel_mode, camera_index);
    }

    SelectionResult SceneManager::applySelectionMask(const std::vector<uint8_t>& mask) {
        if (!selection_service_)
            return {false, 0, "Selection service not initialized"};

        return selection_service_->applyMask(mask, SelectionMode::Replace);
    }

    SelectionResult SceneManager::applySelectionMask(const lfs::core::Tensor& mask) {
        if (!selection_service_)
            return {false, 0, "Selection service not initialized"};

        return selection_service_->applyMask(mask, SelectionMode::Replace);
    }

    void SceneManager::beginSelectionPreview() {
        if (selection_preview_snapshot_)
            return;

        selection_preview_before_ = scene_.captureSelectionState();
        selection_preview_snapshot_ = std::make_unique<op::SceneSnapshot>(*this, "selection.histogram");
        selection_preview_snapshot_->captureSelection();
    }

    SelectionResult SceneManager::previewSelectionMask(const lfs::core::Tensor& mask) {
        if (!selection_service_)
            return {false, 0, "Selection service not initialized"};

        beginSelectionPreview();
        return selection_service_->previewMask(mask, SelectionMode::Replace);
    }

    void SceneManager::commitSelectionPreview() {
        if (!selection_preview_snapshot_)
            return;

        selection_preview_snapshot_->captureAfter();
        op::pushSceneSnapshotIfChanged(std::move(selection_preview_snapshot_));
        selection_preview_before_.reset();
    }

    void SceneManager::cancelSelectionPreview() {
        if (selection_preview_before_) {
            scene_.restoreSelectionState(*selection_preview_before_);
            if (auto* rm = services().renderingOrNull())
                rm->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
        selection_preview_snapshot_.reset();
        selection_preview_before_.reset();
    }

} // namespace lfs::vis
