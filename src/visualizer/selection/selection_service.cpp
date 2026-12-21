/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "selection_service.hpp"
#include "core/camera.hpp"
#include "core/cuda/selection_ops.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/error_bus.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/logger.hpp"
#include "core/services.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/cuda_event_pool.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "gui/gui_manager.hpp"
#include "internal/viewport.hpp"
#include "operation/undo_entry.hpp"
#include "operation/undo_history.hpp"
#include "operator/operator_registry.hpp"
#include "rendering/coordinate_conventions.hpp"
#include "rendering/model_renderability.hpp"
#include "rendering/rendering_manager.hpp"
#include "rendering/selection_ops.hpp"
#include "rendering/viewport_request_builder.hpp"
#include "scene/scene_manager.hpp"
#include "selection_group_mask.hpp"
#include "training/training_manager.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "visualizer_impl.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <exception>
#include <functional>
#include <glm/geometric.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/trigonometric.hpp>
#include <limits>
#include <optional>
#include <shared_mutex>

namespace lfs::vis {

    namespace {
        constexpr float POLYGON_CURSOR_APPEND_EPSILON_PX = 0.5f;
        constexpr float INVALID_SCREEN_POSITION = -1.0e8f;
        constexpr float HOVER_PICK_RADIUS_PX = 12.0f;
        constexpr float RING_PICK_PADDING_PX = 4.0f;
        constexpr float MIN_VOLUME_SELECTION_RADIUS = 1.0e-3f;

        using SplatMotion = RenderingManager::SplatMotion;

        // Geometric selection finds stored positions, so it waits while draws move splats.
        [[nodiscard]] SplatMotion displayedSplatMotion(const RenderingManager* rendering) {
            const auto motion = rendering ? rendering->displayedSplatMotion() : SplatMotion::None;
            if (motion == SplatMotion::CustomEffect)
                return motion;
            if (const auto* gui = services().guiOrNull()) {
                const auto& controller = gui->sequencer();
                const auto& clip = controller.timeline().revealClip();
                if (!clip || controller.playhead() >= clip->end)
                    return SplatMotion::None;
                return lfs::sequencer::revealMovesSplats(clip->effect) ? SplatMotion::Reveal : SplatMotion::None;
            }
            return motion;
        }

        [[nodiscard]] SelectionResult selectionBlocked(const SplatMotion motion, const bool notify = false) {
            const std::string message = LOC(motion == SplatMotion::CustomEffect ? "selection.shader_effect_blocked"
                                                                                : "selection.reveal_moving_blocked");
            if (notify) {
                auto error = lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::FailedPrecondition,
                    .domain = lfs::ErrorDomain::App,
                    .user_message = message,
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
                lfs::ErrorBus::instance().publish(lfs::ErrorNotification{
                    .error = std::move(error),
                    .surface = lfs::ErrorSurface::Toast,
                    .actions = {},
                    .operation_id = lfs::OperationId::generate(),
                });
            }
            return {false, 0, message};
        }

        [[nodiscard]] glm::vec2 screenToRender(const glm::vec2& screen, const SelectionService::ViewportInfo& info) {
            const float scale_x = static_cast<float>(info.render_width) / info.width;
            const float scale_y = static_cast<float>(info.render_height) / info.height;
            return {
                (screen.x - info.x) * scale_x,
                (screen.y - info.y) * scale_y,
            };
        }

        // Orthographic pixels per world unit of a viewer panel's selection raster. The
        // stored zoom, the panel's own or the shared one, refers to the on-screen panel
        // height, while selection projects at the render size.
        [[nodiscard]] float viewerRasterOrthoScale(const Viewport& viewport,
                                                   const SelectionService::ViewportInfo& info,
                                                   const RenderSettings& settings) {
            return viewport.rasterOrthoScale(settings.ortho_scale, info.render_height, info.height);
        }

        [[nodiscard]] std::vector<std::pair<float, float>> screenPointsToRender(
            const std::vector<glm::vec2>& points, const SelectionService::ViewportInfo& info) {
            std::vector<std::pair<float, float>> render_points;
            render_points.reserve(points.size());
            for (const auto& point : points) {
                const auto render = screenToRender(point, info);
                render_points.emplace_back(render.x, render.y);
            }
            return render_points;
        }

        void hashCombine(std::size_t& seed, const std::size_t value) {
            seed ^= value + 0x9e3779b97f4a7c15ull + (seed << 6u) + (seed >> 2u);
        }

        void hashFloat(std::size_t& seed, const float value) {
            std::uint32_t bits = 0;
            static_assert(sizeof(bits) == sizeof(value));
            std::memcpy(&bits, &value, sizeof(bits));
            hashCombine(seed, std::hash<std::uint32_t>{}(bits));
        }

        void hashVec3(std::size_t& seed, const glm::vec3& value) {
            hashFloat(seed, value.x);
            hashFloat(seed, value.y);
            hashFloat(seed, value.z);
        }

        void hashMat3(std::size_t& seed, const glm::mat3& value) {
            const float* const ptr = glm::value_ptr(value);
            for (int i = 0; i < 9; ++i) {
                hashFloat(seed, ptr[i]);
            }
        }

        void hashMat4(std::size_t& seed, const glm::mat4& value) {
            const float* const ptr = glm::value_ptr(value);
            for (int i = 0; i < 16; ++i) {
                hashFloat(seed, ptr[i]);
            }
        }

        [[nodiscard]] std::size_t ringQueryContextKey(const rendering::FrameView& frame,
                                                      const bool equirectangular,
                                                      const std::optional<SplitViewPanelId> panel = std::nullopt) {
            std::size_t key = 0;
            hashMat3(key, frame.rotation);
            hashVec3(key, frame.translation);
            hashCombine(key, std::hash<int>{}(frame.size.x));
            hashCombine(key, std::hash<int>{}(frame.size.y));
            hashCombine(key, std::hash<int>{}(frame.subregion_origin.x));
            hashCombine(key, std::hash<int>{}(frame.subregion_origin.y));
            hashCombine(key, std::hash<int>{}(frame.subregion_full_size.x));
            hashCombine(key, std::hash<int>{}(frame.subregion_full_size.y));
            hashFloat(key, frame.rasterization_scale);
            hashFloat(key, frame.focal_length_mm);
            hashFloat(key, frame.near_plane);
            hashFloat(key, frame.far_plane);
            hashCombine(key, std::hash<bool>{}(frame.orthographic));
            hashFloat(key, frame.ortho_scale);
            hashCombine(key, std::hash<bool>{}(equirectangular));
            hashCombine(key, std::hash<bool>{}(panel.has_value()));
            if (panel) {
                hashCombine(key, std::hash<int>{}(static_cast<int>(*panel)));
            }
            hashCombine(key, std::hash<bool>{}(frame.intrinsics_override.has_value()));
            if (frame.intrinsics_override) {
                hashFloat(key, frame.intrinsics_override->focal_x);
                hashFloat(key, frame.intrinsics_override->focal_y);
                hashFloat(key, frame.intrinsics_override->center_x);
                hashFloat(key, frame.intrinsics_override->center_y);
            }
            return key;
        }

        [[nodiscard]] bool sameRingQueryProjection(const rendering::FrameView& a,
                                                   const rendering::FrameView& b) {
            const auto same_floats = [](const float* lhs, const float* rhs, const std::size_t count) {
                return std::equal(lhs, lhs + count, rhs);
            };
            if (!same_floats(glm::value_ptr(a.rotation), glm::value_ptr(b.rotation), 9) ||
                !same_floats(glm::value_ptr(a.translation), glm::value_ptr(b.translation), 3) ||
                a.size != b.size || a.subregion_origin != b.subregion_origin ||
                a.subregion_full_size != b.subregion_full_size ||
                a.rasterization_scale != b.rasterization_scale ||
                a.focal_length_mm != b.focal_length_mm || a.near_plane != b.near_plane ||
                a.far_plane != b.far_plane || a.orthographic != b.orthographic ||
                a.ortho_scale != b.ortho_scale ||
                a.intrinsics_override.has_value() != b.intrinsics_override.has_value()) {
                return false;
            }
            if (!a.intrinsics_override) {
                return true;
            }
            return a.intrinsics_override->focal_x == b.intrinsics_override->focal_x &&
                   a.intrinsics_override->focal_y == b.intrinsics_override->focal_y &&
                   a.intrinsics_override->center_x == b.intrinsics_override->center_x &&
                   a.intrinsics_override->center_y == b.intrinsics_override->center_y;
        }

        constexpr std::size_t RING_REPLAY_PRIMITIVES_PER_BATCH = 256;

        // Frame of the depth filter box. A depth range that follows the camera is measured
        // from the camera the selection is made through, a finite box keeps its own frame.
        [[nodiscard]] const lfs::geometry::EuclideanTransform& depthFilterFrame(
            const SelectionFilterState& filters, const RenderSettings& settings) {
            return filters.depth_filter_camera &&
                           depthFilterSpansViewport(settings.depth_filter_min, settings.depth_filter_max)
                       ? *filters.depth_filter_camera
                       : settings.depth_filter_transform;
        }

        // The depth filter as the world -> box volume it is evaluated in, or nothing while
        // it is off. The exact ring pick takes it, so its nearest-ring reduction only sees
        // eligible rings.
        [[nodiscard]] std::optional<rendering::BoundingBox> depthFilterVolume(
            const SelectionFilterState& filters, const RenderSettings& settings) {
            if (!filters.depth_filter || !settings.depth_filter_enabled) {
                return std::nullopt;
            }
            return rendering::BoundingBox{
                .min = settings.depth_filter_min,
                .max = settings.depth_filter_max,
                .transform = depthFilterFrame(filters, settings).inv().toMat4()};
        }

        // Everything that decides which rows the selection filters accept. Previews and
        // accumulated strokes are rebuilt when it changes.
        [[nodiscard]] std::size_t resolvedFilterKey(const SelectionFilterState& filters,
                                                    const RenderSettings& settings) {
            std::size_t key = 0;
            hashCombine(key, std::hash<bool>{}(filters.crop_filter));
            hashCombine(key, std::hash<bool>{}(filters.restrict_to_selected_nodes));
            hashCombine(key, std::hash<bool>{}(filters.displayed_rows_only));
            hashCombine(key, std::hash<bool>{}(filters.match_isolation));
            const bool depth_active = filters.depth_filter && settings.depth_filter_enabled;
            hashCombine(key, std::hash<bool>{}(depth_active));
            if (depth_active) {
                hashVec3(key, settings.depth_filter_min);
                hashVec3(key, settings.depth_filter_max);
                hashMat4(key, depthFilterFrame(filters, settings).toMat4());
            }
            return key;
        }

        // One element of a device selection mask. Reads a single byte back.
        [[nodiscard]] bool selectionElement(const core::Tensor& selection, const int index) {
            if (!selection.is_valid() || index < 0 || static_cast<size_t>(index) >= selection.numel()) {
                return false;
            }
            const auto value = selection.slice(0, index, index + 1).cpu().contiguous();
            return value.ptr<bool>()[0];
        }

        void hashTensorIdentity(std::size_t& seed, const core::Tensor* const tensor) {
            const bool valid = tensor && tensor->is_valid();
            hashCombine(seed, std::hash<bool>{}(valid));
            if (!valid) {
                return;
            }
            hashCombine(seed, tensor->debug_id());
            hashCombine(seed, reinterpret_cast<std::size_t>(tensor->data_ptr()));
            hashCombine(seed, tensor->bytes());
            hashCombine(seed, tensor->numel());
            hashCombine(seed, std::hash<int>{}(static_cast<int>(tensor->dtype())));
            hashCombine(seed, std::hash<int>{}(static_cast<int>(tensor->device())));
        }

        [[nodiscard]] std::size_t makeScreenPositionCacheSignature(
            const SceneRenderState& scene_state,
            const rendering::FrameView& frame,
            const bool equirectangular,
            const std::uint64_t projection_generation) {
            std::size_t seed = 0;
            hashCombine(seed, std::hash<std::uint64_t>{}(projection_generation));
            hashCombine(seed, reinterpret_cast<std::size_t>(scene_state.combined_model));
            const std::size_t model_count = scene_state.combined_model
                                                ? static_cast<std::size_t>(scene_state.combined_model->size())
                                                : 0u;
            hashCombine(seed, model_count);
            if (scene_state.combined_model) {
                hashTensorIdentity(seed, &scene_state.combined_model->means());
            }
            hashTensorIdentity(seed, scene_state.transform_indices.get());
            hashCombine(seed, scene_state.model_transforms.size());
            for (const auto& transform : scene_state.model_transforms) {
                hashMat4(seed, transform);
            }
            hashCombine(seed, scene_state.node_visibility_mask.size());
            for (const bool visible : scene_state.node_visibility_mask) {
                hashCombine(seed, std::hash<bool>{}(visible));
            }
            hashCombine(seed, ringQueryContextKey(frame, equirectangular));
            return seed;
        }

        [[nodiscard]] core::Tensor& uploadFloat2PointsToBuffer(
            const std::vector<glm::vec2>& points,
            std::vector<float>& host_buffer,
            core::Tensor& device_buffer) {
            host_buffer.resize(points.size() * 2);
            for (size_t i = 0; i < points.size(); ++i) {
                host_buffer[i * 2] = points[i].x;
                host_buffer[i * 2 + 1] = points[i].y;
            }

            const bool needs_realloc = !device_buffer.is_valid() ||
                                       device_buffer.device() != core::Device::CUDA ||
                                       device_buffer.dtype() != core::DataType::Float32 ||
                                       device_buffer.shape().rank() != 2 ||
                                       device_buffer.size(0) != points.size() ||
                                       device_buffer.size(1) != 2;
            if (needs_realloc) {
                device_buffer = core::Tensor::empty({points.size(), size_t{2}},
                                                    core::Device::CUDA,
                                                    core::DataType::Float32);
            }

            auto host_view = core::Tensor::from_blob(host_buffer.data(),
                                                     {points.size(), size_t{2}},
                                                     core::Device::CPU,
                                                     core::DataType::Float32);
            device_buffer.copy_from(host_view);
            return device_buffer;
        }

        [[nodiscard]] std::optional<std::shared_lock<std::shared_mutex>> acquireLiveModelRenderLock(
            const SceneManager* const scene_manager) {
            std::optional<std::shared_lock<std::shared_mutex>> lock;
            if (const auto* tm = scene_manager ? scene_manager->getTrainerManager() : nullptr) {
                if (const auto* trainer = tm->getTrainer()) {
                    lock.emplace(trainer->getRenderMutex());
                }
            }
            return lock;
        }

        [[nodiscard]] float distanceSquaredToSegment(const glm::vec2 point,
                                                     const glm::vec2 segment_start,
                                                     const glm::vec2 segment_end,
                                                     float* out_t = nullptr) {
            const glm::vec2 delta = segment_end - segment_start;
            const float length_sq = glm::dot(delta, delta);
            const float t =
                (length_sq > 0.0f)
                    ? glm::clamp(glm::dot(point - segment_start, delta) / length_sq, 0.0f, 1.0f)
                    : 0.0f;
            if (out_t) {
                *out_t = t;
            }

            const glm::vec2 closest = segment_start + delta * t;
            const glm::vec2 offset = point - closest;
            return glm::dot(offset, offset);
        }

        [[nodiscard]] core::Tensor ensureCudaBoolMask(const core::Tensor& mask) {
            auto result = (mask.dtype() == core::DataType::Bool) ? mask : mask.to(core::DataType::Bool);
            if (result.device() != core::Device::CUDA) {
                result = result.cuda();
            }
            return result;
        }

        [[nodiscard]] core::Tensor& ensureCudaByteScratchBuffer(core::Tensor& buffer, const size_t size) {
            const bool needs_realloc = !buffer.is_valid() ||
                                       buffer.device() != core::Device::CUDA ||
                                       buffer.dtype() != core::DataType::UInt8 ||
                                       buffer.numel() != size;
            if (needs_realloc) {
                buffer = core::Tensor::empty({size}, core::Device::CUDA, core::DataType::UInt8);
            }
            return buffer;
        }

        [[nodiscard]] std::shared_ptr<core::Tensor> acquireSelectionOutputBuffer(
            std::array<std::shared_ptr<core::Tensor>, 4>& buffers,
            size_t& next_index,
            const size_t size) {
            for (size_t attempt = 0; attempt < buffers.size(); ++attempt) {
                const size_t index = (next_index + attempt) % buffers.size();
                auto& buffer = buffers[index];
                if (buffer && buffer.use_count() != 1) {
                    continue;
                }
                if (!buffer) {
                    buffer = std::make_shared<core::Tensor>();
                }
                (void)ensureCudaByteScratchBuffer(*buffer, size);
                next_index = (index + 1) % buffers.size();
                return buffer;
            }

            // Render-state snapshots or an unusually long-lived count ticket
            // can retain every ring slot. Preserve correctness with a one-off
            // allocation; the normal interactive ring never takes this path.
            auto buffer = std::make_shared<core::Tensor>();
            (void)ensureCudaByteScratchBuffer(*buffer, size);
            return buffer;
        }

        [[nodiscard]] size_t activeSelectionGaussianCount(const SceneManager* const scene_manager) {
            if (!scene_manager) {
                return 0;
            }
            // A count query can use an existing aggregate without starting one.
            const auto& scene = scene_manager->getScene();
            if (const auto* model = scene.peekCombinedModel()) {
                return static_cast<size_t>(model->size());
            }
            return scene.getTotalGaussianCount();
        }

        [[nodiscard]] const core::Tensor* selectionMaskForSize(
            const std::shared_ptr<core::Tensor>& mask,
            const size_t expected_size) {
            if (!mask || !mask->is_valid() || mask->numel() != expected_size) {
                return nullptr;
            }
            return mask.get();
        }

        [[nodiscard]] const core::Tensor* selectionMaskForSize(
            const core::Tensor* const mask,
            const size_t expected_size) {
            if (!mask || !mask->is_valid() || mask->numel() != expected_size) {
                return nullptr;
            }
            return mask;
        }

        [[nodiscard]] bool nodeMaskRestrictsSelection(const std::vector<bool>& node_mask) {
            return std::any_of(node_mask.begin(), node_mask.end(), [](const bool enabled) { return !enabled; });
        }

        [[nodiscard]] std::vector<bool> unlockedVisibleNodeMask(
            const core::Scene& scene,
            const std::vector<bool>& requested_node_mask) {
            const auto combined_slots = scene.getCombinedSplatNodeSlots();
            std::vector<bool> node_mask(combined_slots.size(), false);
            for (const auto& slot : combined_slots) {
                if (slot.slot_index >= node_mask.size()) {
                    continue;
                }
                if (!slot.node || !scene.isNodeEffectivelyVisible(slot.node->id)) {
                    continue;
                }
                node_mask[slot.slot_index] = true;
                for (auto* node = slot.node; node;
                     node = node->parent_id == core::NULL_NODE ? nullptr : scene.getNodeById(node->parent_id)) {
                    if (static_cast<bool>(node->locked)) {
                        node_mask[slot.slot_index] = false;
                        break;
                    }
                }
            }

            if (!requested_node_mask.empty()) {
                if (requested_node_mask.size() != node_mask.size()) {
                    return std::vector<bool>(node_mask.size(), false);
                }
                for (size_t i = 0; i < node_mask.size(); ++i) {
                    node_mask[i] = node_mask[i] && requested_node_mask[i];
                }
            }

            return node_mask;
        }

        [[nodiscard]] bool copySelectionIfSameSize(const core::Tensor& source, core::Tensor& output) {
            if (!source.is_valid() || !output.is_valid() || source.numel() != output.numel()) {
                return false;
            }
            if (source.device() == core::Device::CUDA &&
                output.device() == core::Device::CUDA &&
                source.dtype() == output.dtype() &&
                source.is_contiguous() &&
                output.is_contiguous()) {
                const cudaStream_t source_stream = source.stream();
                const cudaStream_t output_stream = output.stream();

                // Pooled event edges both ways: copy on the source stream after
                // the output's pending work, then hand the result back to the
                // output stream. record_stream keeps the allocator from
                // recycling the output before the cross-stream write retires.
                if (!lfs::core::bridgeStreams(output_stream, source_stream))
                    return false;

                if (const cudaError_t status = cudaMemcpyAsync(output.data_ptr(),
                                                               source.data_ptr(),
                                                               source.bytes(),
                                                               cudaMemcpyDeviceToDevice,
                                                               source_stream);
                    status != cudaSuccess) {
                    LOG_WARN("SelectionService: async selection copy failed: {} ({})",
                             cudaGetErrorName(status),
                             cudaGetErrorString(status));
                    return false;
                }
                output.record_stream(source_stream);

                return lfs::core::bridgeStreams(source_stream, output_stream);
            }
            output.copy_from(source);
            return true;
        }

        [[nodiscard]] core::Tensor visibleNodeScopeMask(
            lfs::core::Scene& scene,
            const size_t visible_count,
            const std::vector<bool>& node_mask) {
            auto scope = core::Tensor::ones({visible_count}, core::Device::CUDA, core::DataType::Bool);
            if (!nodeMaskRestrictsSelection(node_mask)) {
                return scope;
            }

            const auto transform_indices = scene.getTransformIndices();
            if (!transform_indices || !transform_indices->is_valid() ||
                transform_indices->numel() != visible_count) {
                return {};
            }

            if (!rendering::filter_selection_by_node_mask(scope, *transform_indices, node_mask)) {
                return {};
            }
            return scope;
        }

        [[nodiscard]] core::Tensor expandSelectionToSceneMask(
            SceneManager* const scene_manager,
            const core::Tensor& selection,
            const SelectionMode mode,
            const uint8_t group_id,
            const core::Tensor* existing_mask,
            const std::vector<bool>& node_mask) {
            if (!scene_manager || !selection.is_valid()) {
                return {};
            }

            auto& scene = scene_manager->getScene();
            const size_t full_count = scene.getSelectionGaussianCount();
            const bool preserves_active_group =
                mode == SelectionMode::Replace &&
                existing_mask && existing_mask->is_valid() &&
                existing_mask->numel() == full_count;
            const bool scoped_replace = preserves_active_group && nodeMaskRestrictsSelection(node_mask);

            if (selection.numel() == full_count) {
                if (scoped_replace) {
                    const size_t visible_count = activeSelectionGaussianCount(scene_manager);
                    if (visible_count == full_count) {
                        auto scope = visibleNodeScopeMask(scene, visible_count, node_mask);
                        if (!scope.is_valid()) {
                            return {};
                        }
                        auto active_group = existing_mask->eq(group_id);
                        if (active_group.device() != core::Device::CUDA) {
                            active_group = active_group.cuda();
                        }
                        return selection.where(scope, active_group);
                    }
                }
                return selection;
            }

            const size_t visible_count = activeSelectionGaussianCount(scene_manager);
            if (full_count == 0) {
                return {};
            }

            const auto visible_indices = scene.getVisibleSelectionIndices();
            if (selection.numel() == visible_count) {
                if (!visible_indices || !visible_indices->is_valid() ||
                    visible_indices->numel() != visible_count) {
                    return {};
                }
            } else {
                if (!nodeMaskRestrictsSelection(node_mask)) {
                    return {};
                }
                const auto transform_indices = scene.getTransformIndices();
                if (!transform_indices || !transform_indices->is_valid() ||
                    transform_indices->numel() != visible_count ||
                    (visible_indices &&
                     (!visible_indices->is_valid() || visible_indices->numel() != visible_count)) ||
                    (!visible_indices && visible_count != full_count)) {
                    return {};
                }

                auto scope = visibleNodeScopeMask(scene, visible_count, node_mask);
                if (!scope.is_valid()) {
                    return {};
                }
                auto selected_positions = scope.nonzero().squeeze(1);
                if (selected_positions.numel() != selection.numel()) {
                    return {};
                }
                auto selected_indices = visible_indices
                                            ? visible_indices->index_select(0, selected_positions)
                                            : std::move(selected_positions);

                core::Tensor expanded;
                if (preserves_active_group) {
                    expanded = existing_mask->eq(group_id);
                    if (expanded.device() != core::Device::CUDA) {
                        expanded = expanded.cuda();
                    }
                } else {
                    expanded = core::Tensor::zeros({full_count}, core::Device::CUDA, core::DataType::Bool);
                }
                expanded.index_copy_(0, selected_indices, selection);
                return expanded;
            }

            core::Tensor expanded;
            if (preserves_active_group) {
                expanded = existing_mask->eq(group_id);
                if (expanded.device() != core::Device::CUDA) {
                    expanded = expanded.cuda();
                }
            } else {
                expanded = core::Tensor::zeros({full_count}, core::Device::CUDA, core::DataType::Bool);
            }

            const core::Tensor* visible_selection = &selection;
            core::Tensor scoped_selection;
            if (scoped_replace) {
                auto scope = visibleNodeScopeMask(scene, visible_count, node_mask);
                if (!scope.is_valid()) {
                    return {};
                }
                const auto active_group_visible = expanded.index_select(0, *visible_indices).contiguous();
                scoped_selection = selection.where(scope, active_group_visible);
                visible_selection = &scoped_selection;
            }

            expanded.index_copy_(0, *visible_indices, *visible_selection);
            return expanded;
        }

        [[nodiscard]] core::Tensor intersectWithActiveSelection(
            SceneManager* const scene_manager,
            const core::Tensor& selection,
            const core::Tensor* const existing_mask,
            const uint8_t group_id) {
            if (!scene_manager || !selection.is_valid()) {
                return {};
            }

            const size_t selection_count = selection.numel();
            if (!existing_mask || !existing_mask->is_valid()) {
                return core::Tensor::zeros({selection_count}, core::Device::CUDA, core::DataType::Bool);
            }

            auto& scene = scene_manager->getScene();
            const size_t full_count = scene.getSelectionGaussianCount();
            auto active_group = existing_mask->eq(group_id);
            if (active_group.device() != core::Device::CUDA) {
                active_group = active_group.cuda();
            }

            if (selection_count == full_count) {
                return selection.logical_and(active_group);
            }

            const size_t visible_count = activeSelectionGaussianCount(scene_manager);
            const auto visible_indices = scene.getVisibleSelectionIndices();
            if (selection_count != visible_count ||
                !visible_indices ||
                !visible_indices->is_valid() ||
                visible_indices->numel() != visible_count) {
                return {};
            }

            const auto active_visible = active_group.index_select(0, *visible_indices).contiguous();
            return selection.logical_and(active_visible);
        }

        [[nodiscard]] rendering::ViewportData viewportDataFromCamera(const core::Camera& camera) {
            const auto rotation_cpu = camera.R().cpu().to(core::DataType::Float32);
            const auto position_cpu = camera.cam_position().cpu().to(core::DataType::Float32);
            const float* const rotation = rotation_cpu.ptr<float>();
            const float* const position = position_cpu.ptr<float>();

            glm::mat4 scene_transform(1.0f);
            if (auto* const scene_manager = services().sceneOrNull()) {
                if (const auto transform =
                        scene_manager->getScene().getCameraSceneTransformByUid(camera.uid())) {
                    scene_transform = rendering::dataWorldTransformToVisualizerWorld(*transform);
                }
            }

            const auto pose = rendering::visualizerCameraPoseFromDataCameraToWorld(
                glm::transpose(rendering::mat3FromRowMajor3x3(rotation)),
                glm::vec3(position[0], position[1], position[2]),
                scene_transform);

            const int width = std::max(camera.image_width(), camera.camera_width());
            const int height = std::max(camera.image_height(), camera.camera_height());

            // An orthographic dataset camera is calibrated with a pixel density (pixels per
            // world unit) in place of a focal length, for camera_height rows. The view has
            // one isotropic scale and a centered principal point.
            const bool orthographic = camera.camera_model_type() == core::CameraModelType::ORTHO;
            const float ortho_scale =
                orthographic ? rendering::orthoScaleForRasterHeight(camera.focal_y(), height, camera.camera_height())
                             : rendering::DEFAULT_ORTHO_SCALE;

            return rendering::ViewportData{
                .rotation = pose.rotation,
                .translation = pose.translation,
                .size = glm::ivec2(width, height),
                .focal_length_mm = orthographic ? rendering::DEFAULT_FOCAL_LENGTH_MM
                                                : rendering::vFovToFocalLength(glm::degrees(camera.FoVy())),
                .orthographic = orthographic,
                .ortho_scale = ortho_scale,
            };
        }

        [[nodiscard]] bool commandUsesEquirectangular(
            const SceneManager* const scene_manager,
            const int camera_index,
            const bool viewer_equirectangular) {
            if (!scene_manager || camera_index < 0) {
                return viewer_equirectangular;
            }
            const auto cameras = scene_manager->getScene().getAllCameras();
            return camera_index < static_cast<int>(cameras.size()) && cameras[camera_index] &&
                   cameras[camera_index]->camera_model_type() == core::CameraModelType::EQUIRECTANGULAR;
        }

        // Camera frame of a dataset camera, for a depth range measured from that camera.
        [[nodiscard]] std::optional<lfs::geometry::EuclideanTransform> datasetCameraFrame(
            const SceneManager* const scene_manager, const int camera_index) {
            if (!scene_manager || camera_index < 0) {
                return std::nullopt;
            }
            const auto cameras = scene_manager->getScene().getAllCameras();
            if (camera_index >= static_cast<int>(cameras.size()) || !cameras[camera_index]) {
                return std::nullopt;
            }
            const auto view = viewportDataFromCamera(*cameras[camera_index]);
            return lfs::geometry::EuclideanTransform(glm::quat_cast(view.rotation), view.translation);
        }

        [[nodiscard]] core::Tensor uploadModelTransformsToCuda(const std::vector<glm::mat4>& model_transforms) {
            std::vector<float> transform_data(model_transforms.size() * 16);
            for (size_t i = 0; i < model_transforms.size(); ++i) {
                const auto& transform = model_transforms[i];
                for (int row = 0; row < 4; ++row) {
                    for (int col = 0; col < 4; ++col) {
                        transform_data[i * 16 + row * 4 + col] = transform[col][row];
                    }
                }
            }
            return core::Tensor::from_vector(
                       transform_data,
                       {model_transforms.size(), size_t{4}, size_t{4}},
                       core::Device::CPU)
                .cuda();
        }

        [[nodiscard]] rendering::ViewportData viewportDataFromViewer(
            const Viewport& viewport,
            const SelectionService::ViewportInfo& info,
            const RenderSettings& settings) {
            return rendering::ViewportData{
                .rotation = viewport.camera.R,
                .translation = viewport.camera.t,
                .size = glm::ivec2(info.render_width, info.render_height),
                .focal_length_mm = settings.focal_length_mm,
                .orthographic = settings.orthographic,
                .ortho_scale = viewerRasterOrthoScale(viewport, info, settings),
            };
        }

        [[nodiscard]] rendering::FrameView frameViewFromViewport(const rendering::ViewportData& viewport,
                                                                 const glm::vec3& background_color,
                                                                 const float far_plane = rendering::DEFAULT_FAR_PLANE) {
            return rendering::FrameView{
                .rotation = viewport.rotation,
                .translation = viewport.translation,
                .size = viewport.size,
                .focal_length_mm = viewport.focal_length_mm,
                .intrinsics_override = std::nullopt,
                .far_plane = far_plane,
                .orthographic = viewport.orthographic,
                .ortho_scale = viewport.ortho_scale,
                .background_color = background_color,
            };
        }

        [[nodiscard]] std::optional<glm::vec2> projectWorldPointForFrame(
            const rendering::FrameView& frame,
            const glm::vec3& world_point) {
            const glm::vec3 view = glm::transpose(frame.rotation) * (world_point - frame.translation);
            if (!rendering::isFiniteVec3(view) ||
                (!frame.orthographic && view.z >= -1.0e-6f)) {
                return std::nullopt;
            }
            const auto intrinsics = frame.getCameraIntrinsics();
            const float depth = -view.z;
            const float x = frame.orthographic
                                ? intrinsics.center_x + view.x * frame.ortho_scale
                                : intrinsics.center_x + view.x * intrinsics.focal_x / depth;
            const float y = frame.orthographic
                                ? intrinsics.center_y - view.y * frame.ortho_scale
                                : intrinsics.center_y - view.y * intrinsics.focal_y / depth;
            if (!std::isfinite(x) || !std::isfinite(y)) {
                return std::nullopt;
            }
            return glm::vec2{x - 0.5f, y - 0.5f};
        }

        template <typename RenderableT>
        [[nodiscard]] const RenderableT* findRenderableByNodeId(const std::vector<RenderableT>& items,
                                                                const core::NodeId node_id) {
            if (node_id == core::NULL_NODE) {
                return nullptr;
            }
            const auto it = std::find_if(items.begin(), items.end(),
                                         [node_id](const auto& item) { return item.node_id == node_id; });
            return (it == items.end()) ? nullptr : &(*it);
        }

        [[nodiscard]] std::optional<RenderingManager::SelectionCandidateMask> tryBuildVksplatSelectionMask(
            SceneManager* const scene_manager,
            RenderingManager* const rendering_manager,
            const rendering::FrameView& frame_view,
            const bool equirectangular,
            const RenderingManager::VksplatSelectionMaskShape shape,
            const std::vector<glm::vec4>& primitives,
            std::uint32_t* const picked_ring_id_out = nullptr,
            const std::optional<rendering::BoundingBox>& view_volume = std::nullopt,
            const core::Tensor* const eligibility_mask = nullptr,
            const std::optional<SplitViewPanelId> panel = std::nullopt) {
            if (!scene_manager || !rendering_manager || primitives.empty()) {
                return std::nullopt;
            }

            auto result = rendering_manager->buildVksplatSelectionMask(
                *scene_manager, frame_view, equirectangular, shape, primitives, {}, picked_ring_id_out,
                view_volume, eligibility_mask, panel);
            if (result) {
                return std::move(*result);
            }

            const auto settings = rendering_manager->getSettings();
            if (lfs::rendering::isVkSplatBackend(settings.raster_backend)) {
                LOG_DEBUG("SelectionService: VkSplat selection query unavailable, falling back to screen-position path: {}",
                          result.error());
            }
            return std::nullopt;
        }

        [[nodiscard]] std::optional<RenderingManager::SelectionCandidateMask>
        tryBuildVksplatPolygonSelectionMask(
            SceneManager* const scene_manager,
            RenderingManager* const rendering_manager,
            const rendering::FrameView& frame_view,
            const bool equirectangular,
            const std::vector<glm::vec2>& polygon_vertices,
            const std::optional<SplitViewPanelId> panel = std::nullopt) {
            if (!scene_manager || !rendering_manager || polygon_vertices.size() < 3) {
                return std::nullopt;
            }

            auto result = rendering_manager->buildVksplatSelectionMask(
                *scene_manager,
                frame_view,
                equirectangular,
                RenderingManager::VksplatSelectionMaskShape::Polygon,
                {},
                polygon_vertices,
                nullptr,
                std::nullopt,
                nullptr,
                panel);
            if (result) {
                return std::move(*result);
            }

            const auto settings = rendering_manager->getSettings();
            if (lfs::rendering::isVkSplatBackend(settings.raster_backend)) {
                LOG_DEBUG("SelectionService: VkSplat polygon selection query unavailable, falling back to screen-position path: {}",
                          result.error());
            }
            return std::nullopt;
        }

        [[nodiscard]] std::vector<glm::vec4> buildBrushPrimitives(
            const std::vector<glm::vec2>& points,
            const float radius,
            const SelectionService::ViewportInfo& info) {
            std::vector<glm::vec4> primitives;
            if (points.empty() || !info.valid()) {
                return primitives;
            }

            const float scale_x = static_cast<float>(info.render_width) / info.width;
            const float scaled_radius = radius * scale_x;
            constexpr float STEP_FACTOR = 0.5f;
            constexpr int MAX_BRUSH_STEPS = 128;

            for (size_t i = 0; i < points.size(); ++i) {
                const glm::vec2 from = (i == 0) ? points[i] : points[i - 1];
                const glm::vec2 to = points[i];
                const glm::vec2 delta = to - from;
                const float step_spacing = std::max(radius * STEP_FACTOR, 1.0f);
                const int num_steps = std::min(
                    MAX_BRUSH_STEPS,
                    std::max(1, static_cast<int>(std::ceil(glm::length(delta) / step_spacing))));
                for (int step = 0; step < num_steps; ++step) {
                    const float t = (num_steps == 1) ? 1.0f
                                                     : static_cast<float>(step + 1) / static_cast<float>(num_steps);
                    const glm::vec2 sample = from + delta * t;
                    const auto render = screenToRender(sample, info);
                    primitives.emplace_back(render.x, render.y, scaled_radius * scaled_radius, 0.0f);
                }
            }

            return primitives;
        }

        [[nodiscard]] std::shared_ptr<core::Tensor> projectGaussianScreenPositions(
            const core::SplatData& model,
            const rendering::FrameView& frame,
            const bool equirectangular,
            const rendering::GaussianSceneState& scene) {
            if (equirectangular || frame.size.x <= 0 || frame.size.y <= 0 ||
                (frame.orthographic && frame.ortho_scale <= 0.0f)) {
                return nullptr;
            }
            const auto intrinsics = frame.getCameraIntrinsics();

            const size_t count = static_cast<size_t>(model.size());
            if (count == 0) {
                return nullptr;
            }

            try {
                auto means = model.get_means();
                if (!means.is_valid() || means.ndim() != 2 || means.size(0) != count || means.size(1) != 3) {
                    return nullptr;
                }
                assert(means.ndim() == 2);
                assert(means.size(1) == 3);
                assert(means.size(0) == count);
                if (means.dtype() != core::DataType::Float32) {
                    means = means.to(core::DataType::Float32);
                }
                const bool has_exact_transform_indices =
                    scene.transform_indices && scene.transform_indices->is_valid() &&
                    scene.transform_indices->numel() == count;
                const bool requires_transform_indices =
                    (scene.model_transforms && scene.model_transforms->size() > 1 &&
                     std::any_of(scene.model_transforms->begin() + 1, scene.model_transforms->end(),
                                 [&first = scene.model_transforms->front()](const glm::mat4& transform) {
                                     return transform != first;
                                 })) ||
                    (scene.node_visibility_mask.size() > 1 &&
                     std::any_of(scene.node_visibility_mask.begin() + 1, scene.node_visibility_mask.end(),
                                 [first = scene.node_visibility_mask.front()](const bool visible) {
                                     return visible != first;
                                 }));
                if (!has_exact_transform_indices && requires_transform_indices) {
                    return nullptr;
                }
                const float near_clip =
                    rendering::effectiveNearPlane(frame.orthographic, frame.near_plane);
                const float far_clip = rendering::effectiveFarPlane(frame.far_plane);
                if (means.device() == core::Device::CUDA) {
                    try {
                        if (!means.is_valid() || means.numel() == 0 ||
                            means.storage_ptr() == nullptr) {
                            return nullptr;
                        }

                        core::Tensor model_transforms_cuda;
                        const core::Tensor* model_transforms_ptr = nullptr;
                        if (scene.model_transforms && !scene.model_transforms->empty()) {
                            model_transforms_cuda = uploadModelTransformsToCuda(*scene.model_transforms);
                            model_transforms_ptr = &model_transforms_cuda;
                        }

                        core::Tensor transform_indices_cuda;
                        const core::Tensor* transform_indices_ptr = nullptr;
                        if (has_exact_transform_indices) {
                            transform_indices_cuda = *scene.transform_indices;
                            if (transform_indices_cuda.dtype() != core::DataType::Int32) {
                                transform_indices_cuda = transform_indices_cuda.to(core::DataType::Int32);
                            }
                            if (transform_indices_cuda.device() != core::Device::CUDA) {
                                transform_indices_cuda = transform_indices_cuda.cuda();
                            }
                            if (!transform_indices_cuda.is_contiguous()) {
                                transform_indices_cuda = transform_indices_cuda.contiguous();
                            }
                            transform_indices_ptr = &transform_indices_cuda;
                        }

                        const std::array<float, 9> view_rotation_rows{
                            frame.rotation[0].x,
                            frame.rotation[0].y,
                            frame.rotation[0].z,
                            frame.rotation[1].x,
                            frame.rotation[1].y,
                            frame.rotation[1].z,
                            frame.rotation[2].x,
                            frame.rotation[2].y,
                            frame.rotation[2].z,
                        };
                        const std::array<float, 3> translation{
                            frame.translation.x,
                            frame.translation.y,
                            frame.translation.z,
                        };

                        return std::make_shared<core::Tensor>(
                            rendering::project_screen_positions_tensor(
                                means,
                                frame.size.x,
                                frame.size.y,
                                view_rotation_rows,
                                translation,
                                intrinsics.focal_x,
                                intrinsics.focal_y,
                                frame.orthographic,
                                frame.ortho_scale,
                                model_transforms_ptr,
                                transform_indices_ptr,
                                scene.node_visibility_mask,
                                {intrinsics.center_x, intrinsics.center_y},
                                near_clip,
                                far_clip));
                    } catch (const std::exception& e) {
                        LOG_DEBUG("SelectionService: CUDA screen-position projection unavailable, falling back to CPU: {}",
                                  e.what());
                    }
                }
                means = means.cpu().contiguous();
                const float* const means_ptr = means.ptr<float>();
                if (!means_ptr) {
                    return nullptr;
                }

                core::Tensor transform_indices_cpu;
                const std::int32_t* transform_indices = nullptr;
                if (has_exact_transform_indices) {
                    transform_indices_cpu = *scene.transform_indices;
                    if (transform_indices_cpu.dtype() != core::DataType::Int32) {
                        transform_indices_cpu = transform_indices_cpu.to(core::DataType::Int32);
                    }
                    transform_indices_cpu = transform_indices_cpu.cpu().contiguous();
                    transform_indices = transform_indices_cpu.ptr<std::int32_t>();
                }

                static const std::vector<glm::mat4> empty_transforms;
                const std::vector<glm::mat4>* const transforms_ptr = scene.model_transforms;
                const std::vector<glm::mat4>& transforms = transforms_ptr ? *transforms_ptr : empty_transforms;

                std::vector<float> positions(count * 2, INVALID_SCREEN_POSITION);
                for (size_t i = 0; i < count; ++i) {
                    const int transform_index = transform_indices ? transform_indices[i] : 0;
                    if (!scene.node_visibility_mask.empty() && transform_indices) {
                        if (transform_index < 0 ||
                            static_cast<size_t>(transform_index) >= scene.node_visibility_mask.size() ||
                            !scene.node_visibility_mask[static_cast<size_t>(transform_index)]) {
                            continue;
                        }
                    }

                    glm::vec3 world_point(
                        means_ptr[i * 3 + 0],
                        means_ptr[i * 3 + 1],
                        means_ptr[i * 3 + 2]);
                    if (!transforms.empty()) {
                        if (transform_index < 0 ||
                            static_cast<size_t>(transform_index) >= transforms.size()) {
                            continue;
                        }
                        world_point = glm::vec3(
                            transforms[static_cast<size_t>(transform_index)] * glm::vec4(world_point, 1.0f));
                    }

                    const glm::vec3 view =
                        glm::transpose(frame.rotation) * (world_point - frame.translation);
                    if (!rendering::isFiniteVec3(view) ||
                        (!frame.orthographic && view.z >= -1.0e-6f)) {
                        continue;
                    }
                    const float depth = -view.z;
                    if (depth < near_clip || depth > far_clip) {
                        continue;
                    }
                    const float x = frame.orthographic
                                        ? intrinsics.center_x + view.x * frame.ortho_scale
                                        : intrinsics.center_x + view.x * intrinsics.focal_x / depth;
                    const float y = frame.orthographic
                                        ? intrinsics.center_y - view.y * frame.ortho_scale
                                        : intrinsics.center_y - view.y * intrinsics.focal_y / depth;
                    if (!std::isfinite(x) || !std::isfinite(y)) {
                        continue;
                    }
                    positions[i * 2] = x - 0.5f;
                    positions[i * 2 + 1] = y - 0.5f;
                }

                return std::make_shared<core::Tensor>(
                    core::Tensor::from_vector(
                        positions,
                        {count, size_t{2}},
                        core::Device::CPU)
                        .cuda()
                        .contiguous());
            } catch (const std::exception& e) {
                LOG_WARN("SelectionService: failed to project Gaussian screen positions: {}", e.what());
                return nullptr;
            }
        }

        [[nodiscard]] std::optional<int> pickProjectedGaussian(
            const core::Tensor& screen_positions,
            const glm::vec2 cursor_pos,
            const float radius_px = HOVER_PICK_RADIUS_PX) {
            if (!screen_positions.is_valid() || screen_positions.ndim() != 2 ||
                screen_positions.size(1) != 2) {
                return std::nullopt;
            }

            if (screen_positions.device() == core::Device::CUDA &&
                screen_positions.dtype() == core::DataType::Float32) {
                try {
                    const int picked = rendering::pick_projected_gaussian_tensor(
                        screen_positions, cursor_pos.x, cursor_pos.y, radius_px);
                    return picked >= 0 ? std::optional<int>{picked} : std::nullopt;
                } catch (const std::exception& e) {
                    LOG_DEBUG("SelectionService: CUDA projected pick unavailable, falling back to CPU scan: {}",
                              e.what());
                }
            }

            auto cpu = screen_positions;
            if (cpu.dtype() != core::DataType::Float32) {
                cpu = cpu.to(core::DataType::Float32);
            }
            cpu = cpu.cpu().contiguous();
            const float* const data = cpu.ptr<float>();
            if (!data) {
                return std::nullopt;
            }

            const float max_dist_sq = radius_px * radius_px;
            float best_dist_sq = max_dist_sq;
            int best_index = -1;
            const size_t count = cpu.size(0);
            for (size_t i = 0; i < count; ++i) {
                const glm::vec2 pos(data[i * 2], data[i * 2 + 1]);
                if (pos.x < INVALID_SCREEN_POSITION * 0.5f ||
                    pos.y < INVALID_SCREEN_POSITION * 0.5f ||
                    !std::isfinite(pos.x) || !std::isfinite(pos.y)) {
                    continue;
                }
                const glm::vec2 delta = pos - cursor_pos;
                const float dist_sq = glm::dot(delta, delta);
                if (dist_sq <= best_dist_sq) {
                    best_dist_sq = dist_sq;
                    best_index = static_cast<int>(i);
                }
            }
            return best_index >= 0 ? std::optional<int>{best_index} : std::nullopt;
        }

    } // namespace

    SelectionService::PendingSelectionCounts::PendingSelectionCounts() = default;
    SelectionService::PendingSelectionCounts::~PendingSelectionCounts() = default;
    SelectionService::PendingSelectionCounts::PendingSelectionCounts(PendingSelectionCounts&&) noexcept = default;
    SelectionService::PendingSelectionCounts&
    SelectionService::PendingSelectionCounts::operator=(PendingSelectionCounts&&) noexcept = default;

    SelectionService::SelectionService(SceneManager* scene_manager, RenderingManager* rendering_manager)
        : scene_manager_(scene_manager),
          rendering_manager_(rendering_manager) {
        assert(scene_manager_);
        assert(rendering_manager_);
        for (auto& pending : pending_selection_counts_) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&pending.host_counts),
                              (selection::kSelectionGroupCount + 1) * sizeof(int),
                              cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&pending.ready_event, cudaEventDisableTiming) != cudaSuccess) {
                throw std::runtime_error("SelectionService: failed to allocate async count staging");
            }
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&pending_passive_ring_count_.host_counts),
                          (selection::kSelectionGroupCount + 1) * sizeof(int),
                          cudaHostAllocPortable) != cudaSuccess ||
            cudaEventCreateWithFlags(&pending_passive_ring_count_.ready_event, cudaEventDisableTiming) != cudaSuccess) {
            throw std::runtime_error("SelectionService: failed to allocate passive ring staging");
        }
    }

    SelectionService::~SelectionService() {
        for (auto& pending : pending_selection_counts_) {
            if (pending.ready_event) {
                if (pending.pending) {
                    LFS_CUDA_LOG_TEARDOWN(cudaEventSynchronize(pending.ready_event), nullptr,
                                          "selection count teardown: synchronize ready event");
                }
                LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(pending.ready_event), nullptr,
                                      "selection count teardown: destroy ready event");
            }
            if (pending.host_counts) {
                LFS_CUDA_LOG_TEARDOWN(cudaFreeHost(pending.host_counts), nullptr,
                                      "selection count teardown: free pinned counts");
            }
        }
        if (pending_passive_ring_count_.ready_event) {
            if (pending_passive_ring_count_.pending) {
                LFS_CUDA_LOG_TEARDOWN(cudaEventSynchronize(pending_passive_ring_count_.ready_event), nullptr,
                                      "passive ring teardown: synchronize ready event");
            }
            LFS_CUDA_LOG_TEARDOWN(cudaEventDestroy(pending_passive_ring_count_.ready_event), nullptr,
                                  "passive ring teardown: destroy ready event");
        }
        if (pending_passive_ring_count_.host_counts) {
            LFS_CUDA_LOG_TEARDOWN(cudaFreeHost(pending_passive_ring_count_.host_counts), nullptr,
                                  "passive ring teardown: free pinned counts");
        }
    }

    void SelectionService::completePendingSelectionCount(
        PendingSelectionCounts& pending, const bool wait) const {
        if (!pending.pending) {
            return;
        }

        const cudaError_t status = wait ? cudaEventSynchronize(pending.ready_event)
                                        : cudaEventQuery(pending.ready_event);
        if (status == cudaErrorNotReady) {
            return;
        }
        if (status != cudaSuccess) {
            LOG_WARN("SelectionService: async selection count failed: {}",
                     cudaGetErrorString(status));
            pending.pending = false;
            pending.mask.reset();
            pending.undo_entry.reset();
            return;
        }

        auto completed_mask = std::move(pending.mask);
        auto completed_undo_entry = std::move(pending.undo_entry);
        pending.pending = false;

        core::Scene::SelectionGroupCounts group_counts{};
        size_t selected_count = 0;
        for (size_t group = 1; group < group_counts.size(); ++group) {
            const int count = std::max(pending.host_counts[group], 0);
            group_counts[group] = static_cast<size_t>(count);
            selected_count += group_counts[group];
        }

        if (completed_undo_entry) {
            auto metadata = pending.after_metadata;
            metadata.has_selection = selected_count > 0;
            for (auto& group : metadata.groups) {
                group.count = group_counts[group.id];
            }
            completed_undo_entry->captureAfterSelection(completed_mask, std::move(metadata));
            op::pushSceneSnapshotIfChanged(std::move(completed_undo_entry));
        } else {
            passive_ring_has_hit_ = group_counts[1] > 0;
        }

        if (pending.apply_to_scene) {
            auto& scene = scene_manager_->getScene();
            const auto current_mask = scene.getSelectionMask();
            if (current_mask && current_mask.get() == completed_mask.get()) {
                scene.applyDeferredSelectionCounts(selected_count, group_counts);
            }
        }

        pending.after_metadata = {};
    }

    bool SelectionService::queueSelectionCounts(
        const std::shared_ptr<core::Tensor>& mask,
        std::unique_ptr<op::SceneSnapshot>& undo_entry,
        const core::Scene::SelectionStateMetadata& after_metadata) const {
        if (!mask || !mask->is_valid() || mask->device() != core::Device::CUDA) {
            return false;
        }

        PendingSelectionCounts* slot = nullptr;
        for (auto& candidate : pending_selection_counts_) {
            if (!candidate.pending) {
                slot = &candidate;
                break;
            }
        }
        if (!slot) {
            // Keep the bounded ring non-blocking in the normal case. On
            // exhaustion, retire the oldest ticket instead of recounting the
            // whole selection synchronously; the histogram wait is tiny.
            slot = &*std::min_element(
                pending_selection_counts_.begin(), pending_selection_counts_.end(),
                [](const auto& a, const auto& b) { return a.sequence < b.sequence; });
            completePendingSelectionCount(*slot, true);
        }

        rendering::count_selection_groups_async(*mask, slot->scratch);
        rendering::enqueue_selection_group_count_read(
            slot->scratch, slot->host_counts, slot->ready_event);
        slot->mask = mask;
        slot->undo_entry = std::move(undo_entry);
        slot->after_metadata = after_metadata;
        slot->sequence = ++selection_count_sequence_;
        slot->apply_to_scene = true;
        slot->pending = true;
        return true;
    }

    void SelectionService::pollPendingSelectionCounts() const {
        for (auto& pending : pending_selection_counts_) {
            completePendingSelectionCount(pending, false);
        }
    }

    void SelectionService::completePendingSelectionCounts() const {
        for (auto& pending : pending_selection_counts_) {
            completePendingSelectionCount(pending, true);
        }
        completePendingSelectionCount(pending_passive_ring_count_, true);
    }

    bool SelectionService::pollPendingPassiveRingCount() const {
        if (!pending_passive_ring_count_.pending) {
            return false;
        }
        const bool before = passive_ring_has_hit_;
        completePendingSelectionCount(pending_passive_ring_count_, false);
        return before != passive_ring_has_hit_ && !pending_passive_ring_count_.pending;
    }

    SelectionResult SelectionService::selectBrush(float x, float y, float radius, SelectionMode mode,
                                                  int camera_index) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None)
            return selectionBlocked(motion);
        LOG_TIMER("SelectionService::selectBrush");
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }
        const auto filters = commandFilterState(camera_index);
        if (const auto context = resolveCommandViewerContext(camera_index)) {
            core::Tensor selection;
            const glm::vec2 point(context->info.x + x, context->info.y + y);
            if (!buildBrushSelection({point}, radius, selection, &*context)) {
                return {false, 0, "No screen positions"};
            }
            return commitSelection(selection, mode, effectiveNodeMaskForPanel(true, context->panel),
                                   filters, "selection.brush", {}, false, context->panel);
        }
        const auto settings = rendering_manager_->getSettings();
        bool equirectangular = commandUsesEquirectangular(
            scene_manager_, camera_index, settings.equirectangular);
        const std::vector<glm::vec4> primitives{{x, y, radius * radius, 0.0f}};
        if (const auto frame_view = resolveCommandFrameView(camera_index)) {
            if (auto selection = tryBuildVksplatSelectionMask(
                    scene_manager_, rendering_manager_, *frame_view, equirectangular,
                    RenderingManager::VksplatSelectionMaskShape::Brush, primitives)) {
                return commitSelection(selection->mask, mode, effectiveNodeMask(true), filters, "selection.brush");
            }
        }

        const auto screen_positions = resolveCommandScreenPositions(camera_index);
        if (!screen_positions || !screen_positions->is_valid()) {
            return {false, 0, "No screen positions"};
        }

        auto& selection = resetBoolScratchBuffer(command_selection_buffer_, screen_positions->size(0));
        rendering::brush_select_tensor(*screen_positions, x, y, radius, selection);
        return commitSelection(selection, mode, effectiveNodeMask(true), filters, "selection.brush");
    }

    SelectionResult SelectionService::selectRect(float x0, float y0, float x1, float y1, SelectionMode mode,
                                                 int camera_index) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None)
            return selectionBlocked(motion);
        LOG_TIMER("SelectionService::selectRect");
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }
        const auto filters = commandFilterState(camera_index);
        if (const auto context = resolveCommandViewerContext(camera_index)) {
            core::Tensor selection;
            const glm::vec2 origin(context->info.x, context->info.y);
            if (!buildRectangleSelection(origin + glm::vec2(x0, y0), origin + glm::vec2(x1, y1), selection, &*context)) {
                return {false, 0, "No screen positions"};
            }
            return commitSelection(selection, mode, effectiveNodeMaskForPanel(true, context->panel),
                                   filters, "selection.rect", {}, false, context->panel);
        }
        const auto settings = rendering_manager_->getSettings();
        const bool equirectangular = commandUsesEquirectangular(
            scene_manager_, camera_index, settings.equirectangular);
        const std::vector<glm::vec4> primitives{{
            std::min(x0, x1),
            std::min(y0, y1),
            std::max(x0, x1),
            std::max(y0, y1),
        }};
        if (const auto frame_view = resolveCommandFrameView(camera_index)) {
            LOG_TIMER_THRESHOLD("SelectionService::selectRect.vksplat_query", 1.0);
            if (auto selection = tryBuildVksplatSelectionMask(
                    scene_manager_, rendering_manager_, *frame_view, equirectangular,
                    RenderingManager::VksplatSelectionMaskShape::Rectangle, primitives)) {
                return commitSelection(selection->mask, mode, effectiveNodeMask(true), filters, "selection.rect");
            }
        }

        LOG_TIMER_THRESHOLD("SelectionService::selectRect.resolve_screen_positions", 1.0);
        const auto screen_positions = resolveCommandScreenPositions(camera_index);
        if (!screen_positions || !screen_positions->is_valid()) {
            return {false, 0, "No screen positions"};
        }

        auto& selection = resetBoolScratchBuffer(command_selection_buffer_, screen_positions->size(0));
        {
            LOG_TIMER_THRESHOLD("SelectionService::selectRect.rect_select_kernel", 1.0);
            rendering::rect_select_tensor(*screen_positions,
                                          std::min(x0, x1),
                                          std::min(y0, y1),
                                          std::max(x0, x1),
                                          std::max(y0, y1),
                                          selection);
        }
        return commitSelection(selection, mode, effectiveNodeMask(true), filters, "selection.rect");
    }

    std::optional<rendering::FrameView> SelectionService::resolveCommandFrameView(int camera_index) const {
        if (!scene_manager_ || !rendering_manager_) {
            return std::nullopt;
        }
        const auto settings = rendering_manager_->getSettings();
        if (camera_index >= 0) {
            const auto cameras = scene_manager_->getScene().getAllCameras();
            if (camera_index < static_cast<int>(cameras.size()) && cameras[camera_index]) {
                return frameViewFromViewport(
                    viewportDataFromCamera(*cameras[camera_index]),
                    settings.background_color);
            }
            return std::nullopt;
        }
        const auto context = resolveViewerViewportContext();
        if (!context || !context->valid()) {
            return std::nullopt;
        }
        return context->frame_view;
    }

    SelectionResult SelectionService::selectPolygon(const std::vector<glm::vec2>& vertices,
                                                    SelectionMode mode, int camera_index) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None)
            return selectionBlocked(motion);
        LOG_TIMER("SelectionService::selectPolygon");
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }
        if (vertices.size() < 3) {
            return {false, 0, "Polygon requires at least 3 vertices"};
        }

        const auto filters = commandFilterState(camera_index);
        if (const auto context = resolveCommandViewerContext(camera_index)) {
            core::Tensor selection;
            std::vector<glm::vec2> points;
            points.reserve(vertices.size());
            for (const auto& vertex : vertices) {
                points.emplace_back(vertex + glm::vec2(context->info.x, context->info.y));
            }
            if (!buildPolygonSelection(points, selection, &*context)) {
                return {false, 0, "No screen positions"};
            }
            return commitSelection(selection, mode, effectiveNodeMaskForPanel(true, context->panel),
                                   filters, "selection.polygon", {}, false, context->panel);
        }
        const auto settings = rendering_manager_->getSettings();
        bool equirectangular = commandUsesEquirectangular(
            scene_manager_, camera_index, settings.equirectangular);

        if (const auto frame_view = resolveCommandFrameView(camera_index)) {
            if (auto selection = tryBuildVksplatPolygonSelectionMask(
                    scene_manager_, rendering_manager_, *frame_view, equirectangular, vertices)) {
                return commitSelection(selection->mask, mode, effectiveNodeMask(true), filters, "selection.polygon");
            }
        }

        const auto screen_positions = resolveCommandScreenPositions(camera_index);
        if (!screen_positions || !screen_positions->is_valid()) {
            return {false, 0, "No screen positions"};
        }

        auto& selection = resetBoolScratchBuffer(command_selection_buffer_, screen_positions->size(0));
        auto& polygon = uploadFloat2PointsToBuffer(vertices, polygon_vertex_host_buffer_, polygon_vertex_device_buffer_);
        rendering::polygon_select_tensor(*screen_positions, polygon, selection);
        return commitSelection(selection, mode, effectiveNodeMask(true), filters, "selection.polygon");
    }

    SelectionResult SelectionService::selectLasso(const std::vector<glm::vec2>& vertices,
                                                  const SelectionMode mode, const int camera_index) {
        LOG_TIMER("SelectionService::selectLasso");
        auto result = selectPolygon(vertices, mode, camera_index);
        if (result.success) {
            return result;
        }
        if (result.error == "Polygon requires at least 3 vertices") {
            result.error = "Lasso requires at least 3 points";
        }
        return result;
    }

    SelectionResult SelectionService::selectRing(const float x, const float y, const SelectionMode mode,
                                                 const int camera_index) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None)
            return selectionBlocked(motion);
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }

        const auto filters = commandFilterState(camera_index);
        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return {false, 0, "No gaussians"};
        }

        const auto settings = rendering_manager_->getSettings();
        bool equirectangular = commandUsesEquirectangular(
            scene_manager_, camera_index, settings.equirectangular);
        const auto command_context = resolveCommandViewerContext(camera_index);
        std::optional<rendering::FrameView> frame_view;
        glm::vec2 query_point{x, y};
        float query_padding = RING_PICK_PADDING_PX;
        if (command_context && command_context->valid()) {
            frame_view = command_context->frame_view;
            equirectangular = command_context->equirectangular;
            query_point = screenToRender(
                glm::vec2{command_context->info.x + x, command_context->info.y + y},
                command_context->info);
            query_padding = RING_PICK_PADDING_PX *
                            (static_cast<float>(command_context->info.render_width) /
                             command_context->info.width);
        } else if (camera_index >= 0) {
            frame_view = resolveCommandFrameView(camera_index);
        }
        const std::optional<SplitViewPanelId> query_panel =
            command_context && command_context->valid()
                ? std::optional{command_context->panel}
                : std::nullopt;
        const auto node_mask = effectiveNodeMaskForPanel(true, query_panel);
        const std::vector<glm::vec4> primitives{{query_point.x, query_point.y, query_padding, 0.0f}};
        if (frame_view) {
            std::uint32_t picked_ring_id = std::numeric_limits<std::uint32_t>::max();
            const auto eligibility = ringEligibilityMask(filters, node_mask, total, query_panel);
            if (!eligibility) {
                return {false, 0, "Selection filters could not be evaluated"};
            }
            if (auto selection = tryBuildVksplatSelectionMask(
                    scene_manager_, rendering_manager_, *frame_view, equirectangular,
                    RenderingManager::VksplatSelectionMaskShape::Ring, primitives, &picked_ring_id,
                    depthFilterVolume(filters, settings), *eligibility, query_panel);
                selection) {
                if (selection->exact_ring == RenderingManager::ExactRingStatus::Miss) {
                    return {false, 0, "No hovered gaussian"};
                }
                if (selection->exact_ring == RenderingManager::ExactRingStatus::Hit &&
                    picked_ring_id < selection->mask.numel()) {
                    return commitSelection(
                        selection->mask, mode, node_mask, filters, "selection.ring", {},
                        selection->eligibility == RenderingManager::MaskEligibility::Eligible,
                        query_panel);
                }
            }
        }

        std::optional<int> hovered_id;
        if (camera_index >= 0) {
            hovered_id = resolveCommandHoveredGaussianId(x, y, camera_index, filters);
        } else if (testing_hovered_gaussian_id_.has_value()) {
            hovered_id = testing_hovered_gaussian_id_;
        } else if (command_context && command_context->valid()) {
            hovered_id = renderHoveredGaussianIdForViewerContext(
                *command_context,
                {command_context->info.x + x, command_context->info.y + y},
                filters);
        } else {
            hovered_id = resolveCommandHoveredGaussianId(x, y, camera_index, filters);
        }
        if (hovered_id && *hovered_id >= 0 && static_cast<size_t>(*hovered_id) < total) {
            auto& selection = resetBoolScratchBuffer(command_selection_buffer_, total);
            rendering::set_selection_element(selection.ptr<bool>(), *hovered_id, true);
            return commitSelection(selection, mode, node_mask, filters, "selection.ring", {},
                                   !testing_hovered_gaussian_id_.has_value(), query_panel);
        }
        return {false, 0, "No hovered gaussian"};
    }

    SelectionResult SelectionService::selectByColorAt(const float x, const float y, const SelectionMode mode,
                                                      SelectionFilterState filters,
                                                      const int camera_index) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None)
            return selectionBlocked(motion, true);
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }
        if (filters.depth_filter && !filters.depth_filter_camera) {
            filters.depth_filter_camera = datasetCameraFrame(scene_manager_, camera_index);
        }

        const auto hovered_id = resolveCommandHoveredGaussianId(x, y, camera_index, filters);
        if (!hovered_id) {
            return {false, 0, "No hovered gaussian"};
        }

        auto& scene = scene_manager_->getScene();
        const auto* const model = scene.getCombinedModel();
        if (!model) {
            return {false, 0, "No model"};
        }

        const auto& sh0 = model->sh0();
        if (!sh0.is_valid() || *hovered_id < 0 || static_cast<size_t>(*hovered_id) >= sh0.size(0)) {
            return {false, 0, "Invalid color reference"};
        }

        const auto sh0_row = sh0.slice(0, static_cast<size_t>(*hovered_id),
                                       static_cast<size_t>(*hovered_id) + 1)
                                 .cpu()
                                 .contiguous();
        const float* const sh0_data = sh0_row.ptr<float>();
        if (!sh0_data) {
            return {false, 0, "Invalid color data"};
        }

        constexpr float SH_C0 = 0.28209479177387814f;
        const float ref_r = std::clamp(0.5f + sh0_data[0] * SH_C0, 0.0f, 1.0f);
        const float ref_g = std::clamp(0.5f + sh0_data[1] * SH_C0, 0.0f, 1.0f);
        const float ref_b = std::clamp(0.5f + sh0_data[2] * SH_C0, 0.0f, 1.0f);

        constexpr float COLOR_THRESHOLD = 0.2f;
        const auto group_id = scene.getActiveSelectionGroup();
        auto mask = core::cuda::select_by_color(sh0, ref_r, ref_g, ref_b, COLOR_THRESHOLD, group_id);

        return commitSelection(mask,
                               mode,
                               effectiveNodeMask(filters.restrict_to_selected_nodes),
                               filters,
                               "selection.by_color");
    }

    SelectionResult SelectionService::selectBoxVolume(const SelectionMode mode,
                                                      const SelectionCommitOptions options) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None)
            return selectionBlocked(motion);
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }

        const auto gizmo = rendering_manager_->getGizmoState();
        if (!gizmo.cropbox_active) {
            return {false, 0, "No active box selection volume"};
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return {true, 0, {}};
        }

        const glm::mat4 world_to_box = glm::inverse(gizmo.cropbox_transform);
        const float* const transform_ptr = glm::value_ptr(world_to_box);
        const auto crop_t = core::Tensor::from_vector(std::vector<float>(transform_ptr, transform_ptr + 16), {4, 4});
        const auto crop_min =
            core::Tensor::from_vector({gizmo.cropbox_min.x, gizmo.cropbox_min.y, gizmo.cropbox_min.z}, {3});
        const auto crop_max =
            core::Tensor::from_vector({gizmo.cropbox_max.x, gizmo.cropbox_max.y, gizmo.cropbox_max.z}, {3});

        auto selection = core::Tensor::ones({total}, core::Device::CUDA, core::DataType::Bool);
        applyCropFilter(selection, &crop_t, &crop_min, &crop_max, nullptr, nullptr, false);

        auto filters = defaultFilterState();
        filters.crop_filter = false;
        return commitSelection(selection,
                               mode,
                               effectiveNodeMask(filters.restrict_to_selected_nodes),
                               filters,
                               "selection.box",
                               options);
    }

    SelectionResult SelectionService::selectSphereVolume(const SelectionMode mode,
                                                         const SelectionCommitOptions options) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None)
            return selectionBlocked(motion);
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }

        const auto gizmo = rendering_manager_->getGizmoState();
        if (!gizmo.ellipsoid_active) {
            return {false, 0, "No active sphere selection volume"};
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return {true, 0, {}};
        }

        const glm::mat4 world_to_ellipsoid = glm::inverse(gizmo.ellipsoid_transform);
        const float* const transform_ptr = glm::value_ptr(world_to_ellipsoid);
        const auto ellip_t =
            core::Tensor::from_vector(std::vector<float>(transform_ptr, transform_ptr + 16), {4, 4});
        const auto ellip_radii = core::Tensor::from_vector(
            {gizmo.ellipsoid_radii.x, gizmo.ellipsoid_radii.y, gizmo.ellipsoid_radii.z}, {3});

        auto selection = core::Tensor::ones({total}, core::Device::CUDA, core::DataType::Bool);
        applyCropFilter(selection, nullptr, nullptr, nullptr, &ellip_t, &ellip_radii, false);

        auto filters = defaultFilterState();
        filters.crop_filter = false;
        return commitSelection(selection,
                               mode,
                               effectiveNodeMask(filters.restrict_to_selected_nodes),
                               filters,
                               "selection.sphere",
                               options);
    }

    SelectionResult SelectionService::selectAllFiltered() {
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return {true, 0, {}};
        }

        auto filters = defaultFilterState();
        filters.match_isolation = false;
        if (const auto motion = displayedSplatMotion(rendering_manager_);
            (filters.crop_filter || filters.depth_filter) && motion != SplatMotion::None)
            return selectionBlocked(motion, true);
        auto selection = core::Tensor::ones({total}, core::Device::CUDA, core::DataType::Bool);
        return commitSelection(selection,
                               SelectionMode::Replace,
                               effectiveNodeMask(filters.restrict_to_selected_nodes),
                               filters,
                               "selection.all.filtered");
    }

    SelectionResult SelectionService::invertFiltered() {
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return {true, 0, {}};
        }

        auto filters = defaultFilterState();
        filters.match_isolation = false;
        if (const auto motion = displayedSplatMotion(rendering_manager_);
            (filters.crop_filter || filters.depth_filter) && motion != SplatMotion::None)
            return selectionBlocked(motion, true);
        const auto node_mask = effectiveNodeMask(filters.restrict_to_selected_nodes);
        auto filter_mask = core::Tensor::ones({total}, core::Device::CUDA, core::DataType::Bool);
        if (!applyFilters(filter_mask, filters, node_mask)) {
            return {false, 0, "Selection filters could not be evaluated"};
        }

        const auto& scene = scene_manager_->getScene();
        const uint8_t group_id = scene.getActiveSelectionGroup();
        const auto existing_mask = scene.getVisibleSelectionMask();
        const auto* existing = selectionMaskForSize(existing_mask, total);
        const auto current_active = existing
                                        ? existing->eq(group_id)
                                        : core::Tensor::zeros({total}, core::Device::CUDA, core::DataType::Bool);
        const auto any_selected = existing
                                      ? existing->gt(0.0f)
                                      : core::Tensor::zeros({total}, core::Device::CUDA, core::DataType::Bool);
        const auto other_selected = any_selected.logical_and(current_active.logical_not());
        const auto toggle_mask = filter_mask.logical_and(other_selected.logical_not());
        const auto inverted = current_active.logical_xor(toggle_mask);

        return commitSelection(
            inverted, SelectionMode::Replace, node_mask, SelectionFilterState{.displayed_rows_only = false}, "selection.invert.filtered");
    }

    SelectionResult SelectionService::applyMask(const std::vector<uint8_t>& mask, SelectionMode mode) {
        if (!scene_manager_) {
            return {false, 0, "Missing scene manager"};
        }

        const size_t visible_total = activeSelectionGaussianCount(scene_manager_);
        const size_t full_total = scene_manager_->getScene().getSelectionGaussianCount();
        if (full_total == 0 || (mask.size() != visible_total && mask.size() != full_total)) {
            return {false, 0, "Mask size mismatch"};
        }

        auto tensor_mask = core::Tensor::empty({mask.size()}, core::Device::CPU, core::DataType::UInt8);
        std::memcpy(tensor_mask.ptr<uint8_t>(), mask.data(), mask.size() * sizeof(uint8_t));
        return applyMask(tensor_mask, mode);
    }

    SelectionResult SelectionService::applyMask(const core::Tensor& mask, SelectionMode mode) {
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }

        const size_t visible_total = activeSelectionGaussianCount(scene_manager_);
        const size_t full_total = scene_manager_->getScene().getSelectionGaussianCount();
        if (full_total == 0 || (mask.numel() != visible_total && mask.numel() != full_total)) {
            return {false, 0, "Mask size mismatch"};
        }

        return commitSelection(mask, mode, {}, SelectionFilterState{.displayed_rows_only = false}, "selection.mask");
    }

    SelectionResult SelectionService::previewMask(const core::Tensor& mask, SelectionMode mode) {
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }

        const size_t visible_total = activeSelectionGaussianCount(scene_manager_);
        const size_t full_total = scene_manager_->getScene().getSelectionGaussianCount();
        if (full_total == 0 || (mask.numel() != visible_total && mask.numel() != full_total)) {
            return {false, 0, "Mask size mismatch"};
        }

        SelectionCommitOptions options;
        options.push_undo = false;
        return commitSelection(mask, mode, {}, SelectionFilterState{.displayed_rows_only = false}, "selection.preview", options);
    }

    void SelectionService::beginStroke() {
        if (!scene_manager_) {
            return;
        }

        const size_t n = activeSelectionGaussianCount(scene_manager_);
        if (n == 0) {
            return;
        }

        const auto existing = scene_manager_->getScene().getSelectionMask();
        selection_before_stroke_ =
            (existing && existing->is_valid()) ? std::make_shared<core::Tensor>(existing->clone()) : nullptr;

        try {
            (void)resetBoolScratchBuffer(stroke_selection_, n);
        } catch (const std::exception& e) {
            LOG_WARN("SelectionService: could not allocate stroke selection buffer: {}", e.what());
            selection_before_stroke_.reset();
            stroke_selection_ = {};
            stroke_active_ = false;
            return;
        }
        stroke_active_ = true;
    }

    core::Tensor* SelectionService::getStrokeSelection() {
        return stroke_active_ ? &stroke_selection_ : nullptr;
    }

    void SelectionService::applyCropFilterToStroke() {
        if (!stroke_active_ || !stroke_selection_.is_valid()) {
            return;
        }
        applyCropFilter(stroke_selection_);
    }

    SelectionResult SelectionService::finalizeStroke(SelectionMode mode, const std::vector<bool>& node_mask) {
        if (!stroke_active_ || !stroke_selection_.is_valid()) {
            return {false, 0, "No active stroke"};
        }

        const auto result = commitSelection(stroke_selection_, mode,
                                            node_mask.empty() ? effectiveNodeMask(true) : node_mask,
                                            defaultFilterState(), "selection.stroke");

        selection_before_stroke_.reset();
        stroke_selection_ = core::Tensor();
        stroke_active_ = false;

        if (rendering_manager_) {
            rendering_manager_->clearSelectionPreviews();
            rendering_manager_->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }

        return result;
    }

    void SelectionService::cancelStroke() {
        if (selection_before_stroke_ && scene_manager_) {
            scene_manager_->getScene().setSelectionMask(std::make_shared<core::Tensor>(selection_before_stroke_->clone()));
        }
        selection_before_stroke_.reset();
        stroke_selection_ = core::Tensor();
        stroke_active_ = false;

        if (rendering_manager_) {
            rendering_manager_->clearSelectionPreviews();
            rendering_manager_->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
    }

    size_t SelectionService::getTotalGaussianCount() const {
        return activeSelectionGaussianCount(scene_manager_);
    }

    bool SelectionService::hasScreenPositions() const {
        const auto screen_positions = getScreenPositions();
        return screen_positions && screen_positions->is_valid();
    }

    std::shared_ptr<core::Tensor> SelectionService::getScreenPositions() const {
        if (testing_screen_positions_ && testing_screen_positions_->is_valid()) {
            return testing_screen_positions_;
        }
        if (!rendering_manager_) {
            return nullptr;
        }

        const auto context = resolveViewerViewportContext();
        if (!context || !context->info.valid()) {
            return nullptr;
        }

        return getScreenPositionsForContext(*context);
    }

    void SelectionService::setTestingScreenPositions(std::shared_ptr<core::Tensor> screen_positions) {
        testing_screen_positions_ = std::move(screen_positions);
    }

    void SelectionService::setTestingScreenPositionsForCamera(const int camera_index,
                                                              std::shared_ptr<core::Tensor> screen_positions) {
        if (camera_index < 0) {
            return;
        }
        if (screen_positions && screen_positions->is_valid()) {
            testing_camera_screen_positions_[camera_index] = std::move(screen_positions);
            return;
        }
        testing_camera_screen_positions_.erase(camera_index);
    }

    void SelectionService::setTestingViewport(ViewportInfo viewport) {
        testing_viewport_ = std::move(viewport);
    }

    void SelectionService::setTestingHoveredGaussianId(std::optional<int> hovered_gaussian_id) {
        testing_hovered_gaussian_id_ = hovered_gaussian_id;
    }

    const core::Tensor* SelectionService::interactivePreviewSelectionForTesting() const {
        return interactive_selection_.working_selection.is_valid()
                   ? &interactive_selection_.working_selection
                   : nullptr;
    }

    size_t SelectionService::interactiveRingSampleCountForTesting() const {
        return interactive_selection_.ring_samples.size();
    }

    std::optional<SelectionService::ViewerViewportContext> SelectionService::resolveCommandViewerContext(
        const int camera_index) const {
        if (camera_index >= 0) {
            return std::nullopt;
        }
        return resolveViewerViewportContext();
    }

    std::optional<SelectionService::ViewerViewportContext> SelectionService::resolveViewerViewportContext(
        const std::optional<glm::vec2> screen_point,
        const std::optional<SplitViewPanelId> panel_override) const {
        ViewerViewportContext context;
        context.panel = panel_override.value_or(SplitViewPanelId::Left);

        if (testing_viewport_ && testing_viewport_->valid()) {
            static Viewport testing_viewport_source(1, 1);
            context.info = *testing_viewport_;
            context.viewport = &testing_viewport_source;
            const auto settings = rendering_manager_ ? rendering_manager_->getSettings() : RenderSettings{};
            Viewport projection_viewport = testing_viewport_source;
            projection_viewport.windowSize = {context.info.render_width, context.info.render_height};
            context.frame_view = frameViewFromViewport(
                viewportDataFromViewer(projection_viewport, context.info, settings),
                settings.background_color,
                lfs::rendering::effectiveFarPlane(settings.depth_clip_enabled, settings.depth_clip_far));
            context.equirectangular = settings.equirectangular;
            return context;
        }

        auto* const gm = services().guiOrNull();
        if (!rendering_manager_ || !gm || !gm->getViewer()) {
            return std::nullopt;
        }

        const auto viewport_pos = gm->getViewportPos();
        const auto viewport_size = gm->getViewportSize();
        const auto panel = rendering_manager_->resolveViewerPanel(
            gm->getViewer()->getViewport(),
            {viewport_pos.x, viewport_pos.y},
            {viewport_size.x, viewport_size.y},
            screen_point,
            panel_override);
        if (!panel || panel->depth_slot == RenderingManager::ViewerArtifactSlot::None ||
            !panel->sampling_frame) {
            return std::nullopt;
        }

        context.panel = panel->panel;
        context.info = ViewportInfo{
            .x = panel->x,
            .y = panel->y,
            .width = panel->width,
            .height = panel->height,
            .render_width = panel->render_width,
            .render_height = panel->render_height,
        };
        context.viewport = panel->viewport;
        context.frame_view = *panel->sampling_frame;
        context.content_node_id = panel->content_node_id;
        context.equirectangular = panel->equirectangular;
        return context.info.valid() ? std::optional<ViewerViewportContext>(context) : std::nullopt;
    }

    std::shared_ptr<core::Tensor> SelectionService::getScreenPositionsForContext(
        const ViewerViewportContext& context) const {
        if (testing_screen_positions_ && testing_screen_positions_->is_valid()) {
            return testing_screen_positions_;
        }
        if (!context.info.valid()) {
            return nullptr;
        }
        if (!scene_manager_ || !rendering_manager_ || !context.viewport) {
            return nullptr;
        }

        const size_t panel_index = splitViewPanelIndex(context.panel);
        const auto settings = rendering_manager_->getSettings();
        const auto& frame = context.frame_view;

        if (const auto* tm = scene_manager_->getTrainerManager()) {
            if (tm->isCompletionPending() ||
                tm->getState() == TrainingState::Stopping) {
                return nullptr;
            }
        }

        auto render_lock = acquireLiveModelRenderLock(scene_manager_);
        SceneRenderState scene_state;
        std::shared_ptr<core::Tensor> screen_positions;
        if (rendering_manager_->isNodeComparisonActive()) {
            scene_state = scene_manager_->buildRenderState({.metadata_only = true});
            const auto& scene = scene_manager_->getScene();
            const auto sample = resolveNodeComparisonDepthSample(
                scene,
                settings.split_view_offset,
                context.panel,
                settings.split_view_left_node_id,
                settings.split_view_right_node_id);
            if (sample.node &&
                (sample.node->type != core::NodeType::SPLAT ||
                 !scene.isNodeEffectivelyVisible(sample.node->id))) {
                // Non-splat panels (meshes, point clouds) and hidden pinned splats
                // are outside the visible Gaussian selection domain.
                viewport_screen_positions_[panel_index].reset();
                viewport_screen_position_keys_[panel_index] = {};
                return nullptr;
            }
            ScreenPositionCacheKey key{
                .valid = true,
                .signature = makeScreenPositionCacheSignature(
                    scene_state,
                    frame,
                    context.equirectangular,
                    rendering_manager_->getViewportProjectionGeneration()),
            };
            hashCombine(
                key.signature,
                sample.uses_owned_node_model ? reinterpret_cast<std::size_t>(sample.model) : 0u);
            if (viewport_screen_position_keys_[panel_index] == key &&
                viewport_screen_positions_[panel_index] &&
                viewport_screen_positions_[panel_index]->is_valid()) {
                return viewport_screen_positions_[panel_index];
            }

            if (sample.uses_owned_node_model && sample.node &&
                hasRenderableGaussians(sample.model)) {
                std::vector<glm::mat4> node_transforms{
                    scene_coords::nodeVisualizerWorldTransform(scene, sample.node->id)};
                auto local_positions = projectGaussianScreenPositions(
                    *sample.model,
                    frame,
                    context.equirectangular,
                    {.model_transforms = &node_transforms,
                     .transform_indices = nullptr,
                     .node_visibility_mask = {}});
                const size_t visible_count = scene.getTotalGaussianCount();
                const size_t local_count =
                    local_positions && local_positions->is_valid()
                        ? static_cast<size_t>(local_positions->size(0))
                        : 0;
                size_t gaussian_offset = 0;
                bool found_node = false;
                for (const auto& slot : scene.getVisibleSplatNodeSlots()) {
                    if (!slot.node) {
                        continue;
                    }
                    if (slot.node->id == sample.node->id) {
                        found_node = true;
                        break;
                    }
                    const size_t slot_count =
                        slot.node->model
                            ? static_cast<size_t>(slot.node->model->size())
                            : slot.node->gaussian_count.load(std::memory_order_acquire);
                    gaussian_offset += slot_count;
                }
                if (found_node && local_count > 0 &&
                    gaussian_offset + local_count <= visible_count &&
                    local_positions->ndim() == 2 && local_positions->size(1) == 2) {
                    auto expanded = core::Tensor::full(
                        {visible_count, size_t{2}},
                        INVALID_SCREEN_POSITION,
                        local_positions->device(),
                        core::DataType::Float32);
                    expanded.slice(0, gaussian_offset, gaussian_offset + local_count).copy_(*local_positions);
                    screen_positions = std::make_shared<core::Tensor>(std::move(expanded));
                    viewport_screen_positions_[panel_index] = screen_positions;
                    viewport_screen_position_keys_[panel_index] = key;
                    return screen_positions;
                }
                if (!found_node) {
                    viewport_screen_positions_[panel_index].reset();
                    viewport_screen_position_keys_[panel_index] = {};
                    return nullptr;
                }
            }
            // Owned-panel projection was not possible (consolidated nodes, empty
            // panel, or a projection failure). Hover must still work, so fall
            // through to the production combined-model path.
        }

        scene_state = rendering_manager_->buildSelectionRenderState(*scene_manager_, false, context.panel);
        if (!hasRenderableGaussians(scene_state.combined_model)) {
            viewport_screen_positions_[panel_index].reset();
            viewport_screen_position_keys_[panel_index] = {};
            return nullptr;
        }

        const ScreenPositionCacheKey key{
            .valid = true,
            .signature = makeScreenPositionCacheSignature(
                scene_state,
                frame,
                context.equirectangular,
                rendering_manager_->getViewportProjectionGeneration()),
        };
        if (viewport_screen_position_keys_[panel_index] == key &&
            viewport_screen_positions_[panel_index] &&
            viewport_screen_positions_[panel_index]->is_valid()) {
            return viewport_screen_positions_[panel_index];
        }

        screen_positions = projectGaussianScreenPositions(
            *scene_state.combined_model,
            frame,
            context.equirectangular,
            {.model_transforms = &scene_state.model_transforms,
             .transform_indices = scene_state.transform_indices,
             .node_visibility_mask = scene_state.node_visibility_mask});
        viewport_screen_positions_[panel_index] = screen_positions;
        viewport_screen_position_keys_[panel_index] =
            (screen_positions && screen_positions->is_valid()) ? key : ScreenPositionCacheKey{};
        return screen_positions;
    }

    bool SelectionService::beginInteractiveSelection(const SelectionShape shape, const SelectionMode mode,
                                                     const glm::vec2 start_pos, const float brush_radius,
                                                     const SelectionFilterState filters) {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None) {
            (void)selectionBlocked(motion, true);
            return false;
        }
        if (!scene_manager_ || !rendering_manager_) {
            return false;
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return false;
        }

        cancelInteractiveSelection();

        passive_hover_suppressed_ = false;
        interactive_selection_ = {};
        interactive_selection_.active = true;
        interactive_selection_.shape = shape;
        interactive_selection_.mode = mode;
        interactive_selection_.generation = ++interactive_selection_generation_;
        interactive_selection_.filters = filters;
        interactive_selection_.live_depth_filter_enabled = rendering_manager_->getSettings().depth_filter_enabled;
        interactive_selection_.brush_radius = brush_radius;
        interactive_selection_.start_pos = start_pos;
        interactive_selection_.cursor_pos = start_pos;
        interactive_selection_.viewport_context = resolveViewerViewportContext(start_pos);
        if (!interactive_selection_.viewport_context || !interactive_selection_.viewport_context->info.valid()) {
            interactive_selection_ = {};
            return false;
        }
        try {
            (void)resetBoolScratchBuffer(interactive_selection_.working_selection, total);
        } catch (const std::exception& e) {
            LOG_WARN("SelectionService: could not allocate interactive selection preview buffers: {}", e.what());
            interactive_selection_ = {};
            return false;
        }

        switch (shape) {
        case SelectionShape::Brush:
        case SelectionShape::Lasso:
        case SelectionShape::Polygon:
        case SelectionShape::Rings:
            interactive_selection_.points.push_back(start_pos);
            break;
        case SelectionShape::Box:
        case SelectionShape::Sphere:
            interactive_selection_.volume_center_world = resolveInteractivePolygonWorldPoint(start_pos);
            if (!interactive_selection_.volume_center_world) {
                interactive_selection_ = {};
                return false;
            }
            break;
        case SelectionShape::Rectangle:
            break;
        }

        if (shape == SelectionShape::Rings) {
            rememberInteractiveRingSample(start_pos);
        }

        if (shape == SelectionShape::Polygon) {
            if (const auto world_point = resolveInteractivePolygonWorldPoint(start_pos)) {
                interactive_selection_.polygon_world_points.push_back(*world_point);
            }
        }

        refreshInteractivePreview();
        return true;
    }

    void SelectionService::updateInteractiveSelection(const glm::vec2 cursor_pos) {
        if (!interactive_selection_.active) {
            return;
        }

        auto& session = interactive_selection_;
        session.cursor_pos = cursor_pos;

        switch (session.shape) {
        case SelectionShape::Brush:
            if (session.points.empty() || glm::distance(session.points.back(), cursor_pos) > 1.0f) {
                session.points.push_back(cursor_pos);
            }
            break;
        case SelectionShape::Lasso:
            if (session.points.empty() || glm::distance(session.points.back(), cursor_pos) > 3.0f) {
                session.points.push_back(cursor_pos);
            }
            break;
        case SelectionShape::Rectangle:
        case SelectionShape::Box:
        case SelectionShape::Sphere:
            break;
        case SelectionShape::Rings:
            rememberInteractiveRingSample(cursor_pos);
            break;
        case SelectionShape::Polygon:
            if (session.dragged_polygon_vertex >= 0 &&
                static_cast<size_t>(session.dragged_polygon_vertex) < session.points.size()) {
                session.points[session.dragged_polygon_vertex] = cursor_pos;
                if (static_cast<size_t>(session.dragged_polygon_vertex) < session.polygon_world_points.size()) {
                    if (const auto world_point = resolveInteractivePolygonWorldPoint(cursor_pos)) {
                        session.polygon_world_points[session.dragged_polygon_vertex] = *world_point;
                    }
                }
            }
            break;
        }

        session.preview_dirty = true;
    }

    bool SelectionService::appendInteractivePolygonVertex(const glm::vec2 point) {
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon || session.polygon_closed) {
            return false;
        }

        session.cursor_pos = point;
        glm::vec2 close_anchor = session.points.front();
        if (!session.polygon_world_points.empty()) {
            if (const auto projected = projectInteractivePolygonWorldPoint(session.polygon_world_points.front())) {
                close_anchor = *projected;
            }
        }

        if (session.points.size() >= 3 &&
            glm::distance(close_anchor, point) < POLYGON_CLOSE_DISTANCE_PX) {
            session.polygon_closed = true;
        } else {
            session.points.push_back(point);
            if (const auto world_point = resolveInteractivePolygonWorldPoint(point)) {
                session.polygon_world_points.push_back(*world_point);
            }
        }

        session.preview_dirty = true;
        return true;
    }

    bool SelectionService::beginInteractivePolygonVertexDrag(const glm::vec2 point) {
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon || !session.polygon_closed) {
            return false;
        }

        const int vertex = findInteractivePolygonVertexAt(point);
        if (vertex < 0) {
            return false;
        }

        session.dragged_polygon_vertex = vertex;
        session.cursor_pos = point;
        session.preview_dirty = true;
        return true;
    }

    bool SelectionService::insertInteractivePolygonVertex(const glm::vec2 point) {
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon || !session.polygon_closed) {
            return false;
        }

        const int edge = findInteractivePolygonEdgeAt(point);
        if (edge < 0) {
            return false;
        }

        const size_t insert_at = static_cast<size_t>(edge + 1);
        session.points.insert(session.points.begin() + static_cast<std::ptrdiff_t>(insert_at), point);

        if (!session.polygon_world_points.empty()) {
            const auto world_point = resolveInteractivePolygonWorldPoint(point);
            if (!world_point || session.polygon_world_points.size() + 1 != session.points.size()) {
                session.points.erase(session.points.begin() + static_cast<std::ptrdiff_t>(insert_at));
                return false;
            }

            session.polygon_world_points.insert(
                session.polygon_world_points.begin() + static_cast<std::ptrdiff_t>(insert_at), *world_point);
        }

        session.dragged_polygon_vertex = static_cast<int>(insert_at);
        session.cursor_pos = point;
        session.preview_dirty = true;
        return true;
    }

    void SelectionService::endInteractivePolygonVertexDrag() {
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon) {
            return;
        }
        session.dragged_polygon_vertex = -1;
        session.preview_dirty = true;
    }

    bool SelectionService::removeInteractivePolygonVertex(const glm::vec2 point) {
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon || !session.polygon_closed ||
            session.points.size() <= 3) {
            return false;
        }

        const int vertex = findInteractivePolygonVertexAt(point);
        if (vertex < 0) {
            return false;
        }

        if (!session.polygon_world_points.empty()) {
            if (static_cast<size_t>(vertex) >= session.polygon_world_points.size()) {
                return false;
            }
            session.polygon_world_points.erase(
                session.polygon_world_points.begin() + static_cast<std::ptrdiff_t>(vertex));
        }
        session.points.erase(session.points.begin() + static_cast<std::ptrdiff_t>(vertex));

        session.dragged_polygon_vertex = -1;
        session.cursor_pos = point;
        session.preview_dirty = true;
        return true;
    }

    bool SelectionService::undoInteractivePolygonVertex() {
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon || session.points.empty()) {
            return false;
        }
        if (session.points.size() <= 1) {
            return false;
        }

        session.points.pop_back();
        if (session.polygon_world_points.size() >= session.points.size() + 1) {
            session.polygon_world_points.pop_back();
        }
        if (session.dragged_polygon_vertex >= static_cast<int>(session.points.size())) {
            session.dragged_polygon_vertex = -1;
        }
        session.polygon_closed = false;
        session.preview_dirty = true;
        return true;
    }

    SelectionResult SelectionService::finishInteractiveSelection() {
        if (const auto motion = displayedSplatMotion(rendering_manager_); motion != SplatMotion::None) {
            cancelInteractiveSelection();
            return selectionBlocked(motion, true);
        }
        auto& session = interactive_selection_;
        if (!session.active) {
            return {false, 0, "No active interactive selection"};
        }

        core::Tensor selection;
        if (!buildSelectionMaskForInteractiveSession(selection)) {
            return {false, 0, "Interactive selection is incomplete"};
        }

        const char* undo_name = "select.stroke";
        if (session.shape == SelectionShape::Box) {
            undo_name = "selection.box";
        } else if (session.shape == SelectionShape::Sphere) {
            undo_name = "selection.sphere";
        }

        const std::optional<SplitViewPanelId> panel =
            session.viewport_context ? std::optional{session.viewport_context->panel} : std::nullopt;
        const auto result = commitSelection(
            selection, session.mode,
            effectiveNodeMaskForPanel(session.filters.restrict_to_selected_nodes, panel),
            session.filters, undo_name, {},
            session.shape == SelectionShape::Rings, panel);
        clearInteractivePreviewState();
        interactive_selection_ = {};
        return result;
    }

    void SelectionService::cancelInteractiveSelection() {
        clearInteractivePreviewState();
        interactive_selection_ = {};
    }

    void SelectionService::onPlaybackFrameChanged() {
        passive_ring_preview_key_valid_ = false;
        if (!interactive_selection_.active)
            return;
        if (op::operators().isModal(op::BuiltinOp::SelectionStroke))
            op::operators().cancelModalOperator();
        if (interactive_selection_.active)
            cancelInteractiveSelection();
    }

    void SelectionService::updatePassiveRingHoverPreview(const glm::vec2 cursor_pos,
                                                         const SelectionMode mode,
                                                         const SelectionFilterState filters) {
        if (!scene_manager_ || !rendering_manager_ || interactive_selection_.active) {
            return;
        }
        if (!allowPassiveHoverPreview(cursor_pos))
            return;

        const auto context = resolveViewerViewportContext(cursor_pos);
        if (!context || !context->valid()) {
            rendering_manager_->clearCursorPreviewState();
            return;
        }

        if (pollPendingPassiveRingCount()) {
            passive_ring_preview_key_valid_ = false;
        }

        // A passive preview is a render query, not a per-frame animation. Keep
        // its key tied to every input that changes the projected ring and
        // retire the one-element device-side hit flag asynchronously.
        auto hash_combine = [](std::size_t& seed, const auto& value) {
            seed ^= std::hash<std::decay_t<decltype(value)>>{}(value) +
                    static_cast<std::size_t>(0x9e3779b9) + (seed << 6) + (seed >> 2);
        };
        std::size_t preview_key = 0;
        hash_combine(preview_key, scene_manager_->getScene().renderGeneration());
        hash_combine(preview_key, rendering_manager_->selectionIsolationEnabled());
        hash_combine(preview_key, cursor_pos.x);
        hash_combine(preview_key, cursor_pos.y);
        hash_combine(preview_key, static_cast<int>(mode));
        hash_combine(preview_key, filters.crop_filter);
        hash_combine(preview_key, filters.depth_filter);
        hash_combine(preview_key, filters.restrict_to_selected_nodes);
        hash_combine(preview_key, RING_PICK_PADDING_PX);
        hash_combine(preview_key, scene_manager_->getScene().selectionGeneration());
        for (const auto node_id : scene_manager_->getSelectedNodeIds()) {
            hash_combine(preview_key, node_id);
        }
        hash_combine(preview_key, context->panel);
        hash_combine(preview_key, context->info.x);
        hash_combine(preview_key, context->info.y);
        hash_combine(preview_key, context->info.width);
        hash_combine(preview_key, context->info.height);
        hash_combine(preview_key, context->info.render_width);
        hash_combine(preview_key, context->info.render_height);
        // The projection the ring is picked through and the filters that decide whether
        // it is eligible.
        const auto settings = rendering_manager_->getSettings();
        hash_combine(preview_key,
                     ringQueryContextKey(context->frame_view, context->equirectangular, context->panel));
        hash_combine(preview_key, resolvedFilterKey(filters, settings));
        if (passive_ring_preview_key_valid_ && passive_ring_preview_key_ == preview_key) {
            return;
        }

        if (pending_passive_ring_count_.pending) {
            // The command buffer is also the preview source. Defer a changed
            // cursor until the existing ticket retires instead of synchronizing
            // it merely to make room for another hover query.
            return;
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            rendering_manager_->clearCursorPreviewState();
            return;
        }

        auto& selection = resetBoolScratchBuffer(command_selection_buffer_, total);
        int picked_ring_id = -1;
        const auto exact_hit =
            buildRingSelectionForContext(*context, cursor_pos, filters, selection, &picked_ring_id);
        if (!exact_hit.has_value()) {
            const auto hovered_id = renderHoveredGaussianIdForViewerContext(*context, cursor_pos, filters);
            if (hovered_id && *hovered_id >= 0 && static_cast<size_t>(*hovered_id) < selection.numel()) {
                rendering::set_selection_element(selection.ptr<bool>(), *hovered_id, true);
                picked_ring_id = *hovered_id;
            }
        }
        rendering::count_selection_groups_async(selection, pending_passive_ring_count_.scratch);
        rendering::enqueue_selection_group_count_read(
            pending_passive_ring_count_.scratch,
            pending_passive_ring_count_.host_counts,
            pending_passive_ring_count_.ready_event);
        pending_passive_ring_count_.mask = std::make_shared<core::Tensor>(selection);
        pending_passive_ring_count_.apply_to_scene = false;
        pending_passive_ring_count_.sequence = ++selection_count_sequence_;
        pending_passive_ring_count_.pending = true;
        passive_ring_preview_key_ = preview_key;
        passive_ring_preview_key_valid_ = true;

        // The count ticket retires asynchronously on a later frame; the exact ring ID
        // readback above still synchronizes the selection query stream when active.
        const bool hit = passive_ring_has_hit_ && picked_ring_id >= 0;
        if (!hit) {
            picked_ring_id = -1;
        }

        const auto render_cursor = screenToRender(cursor_pos, context->info);
        const bool add_mode = mode != SelectionMode::Remove;
        auto* const preview = hit && picked_ring_id >= 0 ? &command_selection_buffer_ : nullptr;
        // The render shows only the ring under the cursor. Moving within that
        // ring or over empty space needs no new frame.
        if (rendering_manager_->cursorPreviewShows(picked_ring_id, add_mode, context->panel, preview)) {
            return;
        }
        rendering_manager_->setCursorPreviewState(
            true, render_cursor.x, render_cursor.y, 0.0f, add_mode, nullptr, false, 0.0f,
            context->panel, picked_ring_id);
        if (preview) {
            rendering_manager_->setPreviewSelection(preview, add_mode);
        } else {
            rendering_manager_->clearPreviewSelection();
        }
        rendering_manager_->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
    }

    void SelectionService::updatePassiveBrushHoverPreview(const glm::vec2 cursor_pos,
                                                          const float brush_radius,
                                                          const SelectionMode mode) {
        if (!scene_manager_ || !rendering_manager_ || interactive_selection_.active)
            return;
        if (!allowPassiveHoverPreview(cursor_pos))
            return;

        const auto context = resolveViewerViewportContext(cursor_pos);
        if (!context || !context->valid()) {
            rendering_manager_->clearCursorPreviewState();
            return;
        }

        const auto render_cursor = screenToRender(cursor_pos, context->info);
        const float render_radius = brush_radius *
                                    (static_cast<float>(context->info.render_width) /
                                     context->info.width);
        rendering_manager_->setCursorPreviewState(
            true, render_cursor.x, render_cursor.y, render_radius,
            mode != SelectionMode::Remove, nullptr, false, 0.0f, context->panel, -1, false);
    }

    void SelectionService::suppressPassiveHoverPreview() {
        passive_hover_suppressed_ = last_passive_hover_position_.has_value();
        if (rendering_manager_) {
            rendering_manager_->clearCursorPreviewState();
            rendering_manager_->clearPreviewSelection();
        }
    }

    bool SelectionService::allowPassiveHoverPreview(const glm::vec2 cursor_pos) {
        if (last_passive_hover_position_ != cursor_pos)
            passive_hover_suppressed_ = false;
        last_passive_hover_position_ = cursor_pos;
        return !passive_hover_suppressed_;
    }

    void SelectionService::refreshInteractivePreview() {
        auto& session = interactive_selection_;
        if (!session.active || !rendering_manager_) {
            return;
        }

        syncInteractiveFilterState();
        const bool continuous_refresh = (session.shape == SelectionShape::Polygon) ||
                                        (session.shape == SelectionShape::Rings);
        if (!session.preview_dirty && !continuous_refresh) {
            return;
        }
        if (!session.viewport_context || !session.viewport_context->info.valid()) {
            return;
        }
        const auto& context = *session.viewport_context;
        // Polygon and ring previews also follow the camera and the model. Refresh
        // them when one of those changed, not on every frame.
        std::optional<std::size_t> view_key;
        if (continuous_refresh && context.viewport) {
            view_key = interactivePreviewViewKey(context);
            if (!session.preview_dirty && session.preview_view_key == view_key) {
                return;
            }
            if (session.shape == SelectionShape::Rings && session.preview_view_key &&
                session.preview_view_key != view_key) {
                session.ring_filters_stale = true;
            }
        }
        LOG_TIMER("SelectionService::refreshInteractivePreview");

        const auto& info = context.info;
        const bool add_mode = (session.mode != SelectionMode::Remove);

        {
            LOG_TIMER("SelectionService::refreshInteractivePreview.geometry");

            rendering_manager_->clearRectPreview();
            rendering_manager_->clearPolygonPreview();
            rendering_manager_->clearLassoPreview();
            rendering_manager_->clearPreviewSelection();
            if (session.shape != SelectionShape::Brush && session.shape != SelectionShape::Rings) {
                rendering_manager_->clearCursorPreviewState();
            }

            switch (session.shape) {
            case SelectionShape::Brush: {
                const auto render_cursor = screenToRender(session.cursor_pos, info);
                const float radius = session.brush_radius * (static_cast<float>(info.render_width) / info.width);
                rendering_manager_->setCursorPreviewState(
                    true, render_cursor.x, render_cursor.y, radius, add_mode, nullptr, false, 0.0f, context.panel);
                break;
            }
            case SelectionShape::Rectangle: {
                const auto render_start = screenToRender(session.start_pos, info);
                const auto render_end = screenToRender(session.cursor_pos, info);
                rendering_manager_->setRectPreview(
                    render_start.x, render_start.y, render_end.x, render_end.y, add_mode, context.panel, true);
                break;
            }
            case SelectionShape::Polygon: {
                if (!session.polygon_world_points.empty()) {
                    rendering_manager_->setPolygonPreviewWorldSpace(
                        session.polygon_world_points,
                        shouldClosePolygonPreview(),
                        add_mode,
                        context.panel);
                } else {
                    rendering_manager_->setPolygonPreview(
                        screenPointsToRender(getPolygonPreviewPoints(), info),
                        shouldClosePolygonPreview(),
                        add_mode,
                        context.panel);
                }
                break;
            }
            case SelectionShape::Lasso:
                rendering_manager_->setLassoPreview(
                    screenPointsToRender(session.points, info), add_mode, context.panel, true);
                break;
            case SelectionShape::Rings: {
                const auto render_cursor = screenToRender(session.cursor_pos, info);
                rendering_manager_->setCursorPreviewState(
                    true, render_cursor.x, render_cursor.y, 0.0f, add_mode, nullptr, false, 0.0f,
                    context.panel, -1);
                break;
            }
            case SelectionShape::Box:
            case SelectionShape::Sphere:
                if (const auto geometry = buildInteractiveVolumeGeometry()) {
                    publishInteractiveVolumeGeometry(*geometry);
                }
                break;
            }
        }

        {
            LOG_TIMER("SelectionService::refreshInteractivePreview.live_mask");
            if (session.shape == SelectionShape::Rings) {
                rememberInteractiveRingSample(session.cursor_pos);
            }
            core::Tensor selection;
            int picked_ring_id = -1;
            const bool has_preview_selection =
                (session.shape == SelectionShape::Brush)
                    ? buildInteractiveBrushPreviewIncremental()
                    : buildSelectionMaskForInteractiveSession(selection, true, &picked_ring_id);
            if (has_preview_selection && (session.shape != SelectionShape::Rings || session.ring_has_hit)) {
                rendering_manager_->setPreviewSelection(&interactive_selection_.working_selection, add_mode);
            }
            if (session.shape == SelectionShape::Rings) {
                const auto render_cursor = screenToRender(session.cursor_pos, info);
                rendering_manager_->setCursorPreviewState(
                    true, render_cursor.x, render_cursor.y, 0.0f, add_mode, nullptr, false, 0.0f,
                    context.panel, picked_ring_id);
            }
        }

        rendering_manager_->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        session.preview_dirty = false;
        session.preview_view_key = view_key;
    }

    std::size_t SelectionService::interactivePreviewViewKey(const ViewerViewportContext& context) const {
        auto hash_combine = [](std::size_t& seed, const auto& value) {
            seed ^= std::hash<std::decay_t<decltype(value)>>{}(value) +
                    static_cast<std::size_t>(0x9e3779b9) + (seed << 6) + (seed >> 2);
        };
        std::size_t key = 0;
        hash_combine(key, scene_manager_ ? scene_manager_->getScene().renderGeneration() : 0);
        hash_combine(key, scene_manager_ ? scene_manager_->getScene().selectionGeneration() : 0);
        hash_combine(key, context.panel);
        hash_combine(key, context.info.x);
        hash_combine(key, context.info.y);
        hash_combine(key, context.info.width);
        hash_combine(key, context.info.height);
        hash_combine(key, context.info.render_width);
        hash_combine(key, context.info.render_height);
        const auto settings = rendering_manager_->getSettings();
        hash_combine(key, ringQueryContextKey(context.frame_view, context.equirectangular));
        hash_combine(key, resolvedFilterKey(interactive_selection_.filters, settings));
        return key;
    }

    void SelectionService::syncInteractiveFilterState() {
        auto& session = interactive_selection_;
        if (!session.active || !rendering_manager_) {
            return;
        }

        // A stroke keeps the choice it was started with until the depth filter itself is
        // switched while it is drawn; from then on it follows the switch.
        const auto settings = rendering_manager_->getSettings();
        if (settings.depth_filter_enabled != session.live_depth_filter_enabled) {
            session.live_depth_filter_enabled = settings.depth_filter_enabled;
            session.filters.depth_filter = settings.depth_filter_enabled;
        }

        const std::size_t key = resolvedFilterKey(session.filters, settings);
        if (session.filter_key == key) {
            return;
        }
        const bool stroke_built = session.filter_key.has_value();
        session.filter_key = key;
        if (!stroke_built) {
            return;
        }

        // Rows the previous filters rejected may pass the new ones. The accumulated
        // stroke holds filtered rows only, so it is built again from the stroke itself.
        session.preview_brush_point_count = 0;
        session.ring_filters_stale = true;
        session.ring_processed_sample_count = 0;
        session.preview_dirty = true;
    }

    SelectionResult SelectionService::commitSelection(const core::Tensor& selection, const SelectionMode mode,
                                                      const std::vector<bool>& node_mask,
                                                      const SelectionFilterState& filters,
                                                      const char* undo_name,
                                                      const SelectionCommitOptions options,
                                                      const bool filters_preapplied,
                                                      const std::optional<SplitViewPanelId> panel) {
        LOG_TIMER("SelectionService::commitSelection");
        if (!scene_manager_ || !rendering_manager_) {
            return {false, 0, "Missing managers"};
        }
        auto& scene = scene_manager_->getScene();
        const auto effective_node_mask = unlockedVisibleNodeMask(scene, node_mask);
        pollPendingSelectionCounts();
        auto selection_mask = [&] {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.ensure_cuda_bool_mask", 1.0);
            return ensureCudaBoolMask(selection);
        }();
        if (!selection_mask.is_valid()) {
            return {false, 0, "Invalid selection mask"};
        }

        if (selection_mask.device() == core::Device::CUDA) {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.sync_selection_stream", 1.0);
            try {
                // Filters write this mask in place. Hand it off to the commit stream
                // so filtering and mask application are ordered on the same stream.
                selection_mask.set_stream(core::getCurrentCUDAStream());
            } catch (const std::exception& e) {
                return {false, 0, e.what()};
            }
        }

        {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.apply_filters", 1.0);
            // An unfiltered mask must not replace the selection.
            if (!filters_preapplied &&
                !applyFilters(selection_mask, filters, effective_node_mask, panel)) {
                return {false, 0, "Selection filters could not be evaluated"};
            }
        }

        const auto existing_mask = scene.getSelectionMask();
        const uint8_t group_id = scene.getActiveSelectionGroup();
        const size_t full_count = scene.getSelectionGaussianCount();
        const core::Tensor* const base_full_mask = selectionMaskForSize(options.base_selection, full_count);
        const core::Tensor* const existing_full_mask =
            base_full_mask ? base_full_mask : selectionMaskForSize(existing_mask, full_count);
        const bool using_base_selection = base_full_mask != nullptr;

        const bool intersect_mode = (mode == SelectionMode::Intersect);
        if (intersect_mode) {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.intersect_active_selection", 1.0);
            selection_mask = intersectWithActiveSelection(scene_manager_, selection_mask, existing_full_mask, group_id);
            if (!selection_mask.is_valid()) {
                return {false, 0, "Selection size mismatch"};
            }
        }

        const SelectionMode apply_mode = intersect_mode ? SelectionMode::Replace : mode;
        const size_t selection_count = selection_mask.numel();
        const bool add_mode = (apply_mode != SelectionMode::Remove);
        const bool replace_mode = (apply_mode == SelectionMode::Replace);
        const bool node_scope_restricts = nodeMaskRestrictsSelection(effective_node_mask);
        const bool scoped_replace = replace_mode && existing_full_mask && node_scope_restricts;

        std::shared_ptr<core::Tensor> commit_transform_indices;
        const std::vector<bool>* commit_node_mask = nullptr;
        if (node_scope_restricts) {
            commit_transform_indices = scene.getTransformIndices();
            if (commit_transform_indices &&
                commit_transform_indices->is_valid() &&
                commit_transform_indices->numel() == selection_count) {
                commit_node_mask = &effective_node_mask;
            }
        }

        core::Tensor scene_selection_mask;
        std::shared_ptr<core::Tensor> visible_indices;
        bool use_indexed_commit = false;
        if (selection_count == full_count) {
            if (!scoped_replace || commit_node_mask) {
                LOG_TIMER_THRESHOLD("SelectionService::commitSelection.expand_full_scene_mask", 1.0);
                scene_selection_mask = selection_mask;
            }
        } else {
            const size_t visible_count = activeSelectionGaussianCount(scene_manager_);
            const auto candidate_visible_indices = scene.getVisibleSelectionIndices();
            if (selection_count == visible_count && full_count > 0 &&
                candidate_visible_indices &&
                candidate_visible_indices->is_valid() &&
                candidate_visible_indices->numel() == selection_count &&
                (!scoped_replace || commit_node_mask)) {
                LOG_TIMER_THRESHOLD("SelectionService::commitSelection.expand_visible_selection", 1.0);
                visible_indices = candidate_visible_indices;
                use_indexed_commit = true;
            }
        }

        if (!scene_selection_mask.is_valid() && !use_indexed_commit) {
            scene_selection_mask = [&] {
                LOG_TIMER_THRESHOLD("SelectionService::commitSelection.expand_scene_mask", 1.0);
                return expandSelectionToSceneMask(
                    scene_manager_, selection_mask, apply_mode, group_id,
                    existing_full_mask,
                    effective_node_mask);
            }();
        }
        if (!scene_selection_mask.is_valid() && !use_indexed_commit) {
            return {false, 0, "Selection size mismatch"};
        }
        const size_t n = use_indexed_commit ? full_count : scene_selection_mask.numel();

        auto locked_groups = [&] {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.upload_locked_group_mask", 1.0);
            return selection::upload_locked_group_mask(
                scene, locked_groups_device_mask_, locked_groups_host_mask_, locked_groups_host_mask_valid_);
        }();
        if (!locked_groups) {
            return {false, 0, locked_groups.error()};
        }

        const core::Tensor empty_mask;
        const auto* existing_ptr = using_base_selection
                                       ? selectionMaskForSize(base_full_mask, n)
                                       : selectionMaskForSize(existing_mask, n);
        const auto& existing_ref = existing_ptr ? *existing_ptr : empty_mask;
        auto output_mask = acquireSelectionOutputBuffer(
            selection_output_buffers_, selection_output_buffer_index_, n);
        auto& output_mask_tensor = *output_mask;
        const std::vector<bool> empty_node_mask;
        const auto& final_node_mask = commit_node_mask ? *commit_node_mask : empty_node_mask;

        if (use_indexed_commit) {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.apply_selection_group_indexed_tensor_mask", 1.0);
            rendering::apply_selection_group_indexed_tensor_mask(
                selection_mask, *visible_indices, existing_ref, output_mask_tensor, group_id, *locked_groups,
                add_mode, commit_transform_indices.get(), final_node_mask, replace_mode);
        } else {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.apply_selection_group_tensor_mask", 1.0);
            rendering::apply_selection_group_tensor_mask(
                scene_selection_mask, existing_ref, output_mask_tensor, group_id, *locked_groups,
                add_mode, commit_transform_indices.get(), final_node_mask, replace_mode,
                nullptr);
        }

        std::unique_ptr<op::SceneSnapshot> entry;
        if (options.push_undo) {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.snapshot_capture_selection", 1.0);
            entry = std::make_unique<op::SceneSnapshot>(*scene_manager_, undo_name);
            // The exact after-state is captured when the asynchronous count
            // ticket completes; mark the operation as potentially changed so
            // large masks keep the dense undo representation without waiting
            // for a host reduction here.
            entry->setSelectionChangeHint(true, true);
            entry->captureSelection();
        }

        // Transfer ownership of the completed output buffer to the scene. The
        // ring will not reuse it while the scene, renderer, or count ticket
        // still holds a reference.
        auto new_selection = std::move(output_mask);
        {
            LOG_TIMER_THRESHOLD("SelectionService::commitSelection.install_selection_mask", 1.0);
            // The mask is installed immediately; its 257-word group histogram
            // is copied to pinned host memory and applied by pollPending...
            // once the GPU has completed. No selection command waits for D2H.
            scene.setSelectionMaskDeferred(new_selection, true, scene.selectedCount());
        }
        if (!queueSelectionCounts(new_selection, entry, scene.captureSelectionStateMetadata())) {
            // This is reserved for CPU/non-selection masks. CUDA selection
            // masks always use a bounded asynchronous ticket.
            scene.updateSelectionGroupCounts();
            if (entry) {
                entry->captureAfter();
                op::pushSceneSnapshotIfChanged(std::move(entry));
            }
        }

        // Pick up a ticket that completed during the commit without turning
        // the common path into a blocking readback.
        pollPendingSelectionCounts();
        size_t selected_count = scene.selectedCount();
        // Tiny synthetic scenes are also used by command-level callers that
        // expect SelectionResult to be self-contained. The histogram remains
        // the normal asynchronous path; only this bounded case drains it so
        // an empty filtered ring can retire its mask before the caller reads
        // the result. Large interactive scenes never take this path.
        constexpr size_t IMMEDIATE_RESULT_COUNT_MAX = 4096;
        if (n <= IMMEDIATE_RESULT_COUNT_MAX) {
            completePendingSelectionCounts();
            selected_count = scene.selectedCount();
        }

        rendering_manager_->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        return {true, selected_count, {}};
    }

    std::shared_ptr<core::Tensor> SelectionService::resolveCommandScreenPositions(const int camera_index) const {
        if (camera_index >= 0) {
            if (const auto it = testing_camera_screen_positions_.find(camera_index);
                it != testing_camera_screen_positions_.end() &&
                it->second &&
                it->second->is_valid()) {
                return it->second;
            }
            if (auto remote_positions = renderScreenPositionsForCamera(camera_index);
                remote_positions && remote_positions->is_valid()) {
                return remote_positions;
            }
            return nullptr;
        }
        return getScreenPositions();
    }

    std::shared_ptr<core::Tensor> SelectionService::renderScreenPositionsForCamera(const int camera_index) const {
        if (!scene_manager_ || !rendering_manager_ || camera_index < 0) {
            return nullptr;
        }

        auto render_lock = acquireLiveModelRenderLock(scene_manager_);
        auto cameras = scene_manager_->getScene().getAllCameras();
        if (camera_index >= static_cast<int>(cameras.size()) || !cameras[camera_index]) {
            return nullptr;
        }

        auto scene_state = rendering_manager_->buildSelectionRenderState(*scene_manager_);
        if (!scene_state.combined_model || scene_state.combined_model->size() == 0) {
            return nullptr;
        }

        const auto settings = rendering_manager_->getSettings();
        const auto viewport = viewportDataFromCamera(*cameras[camera_index]);
        const auto frame = frameViewFromViewport(viewport, settings.background_color);
        return projectGaussianScreenPositions(
            *scene_state.combined_model,
            frame,
            commandUsesEquirectangular(scene_manager_, camera_index, settings.equirectangular),
            {.model_transforms = &scene_state.model_transforms,
             .transform_indices = scene_state.transform_indices,
             .node_visibility_mask = scene_state.node_visibility_mask});
    }

    std::shared_ptr<core::Tensor> SelectionService::renderScreenPositionsForCurrentViewport() const {
        const auto context = resolveViewerViewportContext();
        if (!context) {
            return nullptr;
        }
        return getScreenPositionsForContext(*context);
    }

    std::optional<int> SelectionService::resolveCommandHoveredGaussianId(const float x, const float y,
                                                                         const int camera_index,
                                                                         const SelectionFilterState& filters) {
        if (camera_index >= 0) {
            const bool testing_camera = testing_camera_screen_positions_.contains(camera_index);
            const auto cameras = scene_manager_ ? scene_manager_->getScene().getAllCameras()
                                                : std::vector<std::shared_ptr<core::Camera>>{};
            const bool dataset_camera = camera_index < static_cast<int>(cameras.size()) &&
                                        cameras[camera_index] != nullptr;
            if (!testing_camera && !dataset_camera) {
                return std::nullopt;
            }
        }
        if (testing_hovered_gaussian_id_.has_value()) {
            return testing_hovered_gaussian_id_;
        }

        if (camera_index >= 0) {
            return renderHoveredGaussianIdForCamera(x, y, camera_index, filters);
        }

        return renderHoveredGaussianIdForCurrentViewport(x, y, filters);
    }

    std::optional<int> SelectionService::renderHoveredGaussianIdForCamera(const float x, const float y,
                                                                          const int camera_index,
                                                                          const SelectionFilterState& filters) {
        if (!scene_manager_ || camera_index < 0) {
            return std::nullopt;
        }

        auto cameras = scene_manager_->getScene().getAllCameras();
        if (camera_index >= static_cast<int>(cameras.size()) || !cameras[camera_index]) {
            return std::nullopt;
        }

        const auto settings = rendering_manager_ ? rendering_manager_->getSettings() : RenderSettings{};
        return renderHoveredGaussianId(
            frameViewFromViewport(viewportDataFromCamera(*cameras[camera_index]), settings.background_color),
            commandUsesEquirectangular(scene_manager_, camera_index, settings.equirectangular),
            {x, y}, filters);
    }

    std::optional<int> SelectionService::renderHoveredGaussianIdForViewerContext(
        const ViewerViewportContext& context,
        const glm::vec2 cursor_pos,
        const SelectionFilterState& filters) const {
        if (!context.valid()) {
            return std::nullopt;
        }

        const auto screen_positions = getScreenPositionsForContext(context);
        if (!screen_positions || !screen_positions->is_valid()) {
            return std::nullopt;
        }
        return pickHoveredGaussianIdFromScreenPositions(
            *screen_positions,
            screenToRender(cursor_pos, context.info),
            filters,
            context.panel);
    }

    std::optional<int> SelectionService::renderHoveredGaussianIdForCurrentViewport(
        const float x, const float y, const SelectionFilterState& filters) {
        const auto context = resolveViewerViewportContext(glm::vec2{x, y});
        if (!context) {
            return std::nullopt;
        }
        return renderHoveredGaussianIdForViewerContext(*context, {x, y}, filters);
    }

    std::optional<int> SelectionService::renderHoveredGaussianId(
        const rendering::FrameView& frame_view,
        const bool equirectangular,
        const glm::vec2 cursor_pos,
        const SelectionFilterState& filters) const {
        if (!scene_manager_ || !rendering_manager_) {
            return std::nullopt;
        }

        auto render_lock = acquireLiveModelRenderLock(scene_manager_);
        auto scene_state = rendering_manager_->buildSelectionRenderState(*scene_manager_);
        if (!scene_state.combined_model || scene_state.combined_model->size() == 0) {
            return std::nullopt;
        }

        auto screen_positions = projectGaussianScreenPositions(
            *scene_state.combined_model,
            frame_view,
            equirectangular,
            {.model_transforms = &scene_state.model_transforms,
             .transform_indices = scene_state.transform_indices,
             .node_visibility_mask = scene_state.node_visibility_mask});
        render_lock.reset();
        if (!screen_positions || !screen_positions->is_valid()) {
            return std::nullopt;
        }

        return pickHoveredGaussianIdFromScreenPositions(*screen_positions, cursor_pos, filters);
    }

    std::optional<int> SelectionService::pickHoveredGaussianIdFromScreenPositions(
        const core::Tensor& screen_positions,
        const glm::vec2 cursor_pos,
        const SelectionFilterState& filters,
        const std::optional<SplitViewPanelId> panel) const {
        if (!scene_manager_) {
            return std::nullopt;
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0 || !screen_positions.is_valid() || screen_positions.ndim() != 2 ||
            screen_positions.size(1) != 2) {
            return std::nullopt;
        }
        const auto node_mask = effectiveNodeMaskForPanel(filters.restrict_to_selected_nodes, panel);

        // Rows the filters reject are not pickable. They leave the candidates before the
        // nearest row is chosen, so an eligible row behind a rejected one stays reachable.
        auto positions = screen_positions;
        const bool filter_first = screen_positions.size(0) == total;
        if (filter_first) {
            auto eligible = core::Tensor::ones({total}, core::Device::CUDA, core::DataType::Bool);
            if (!applyFilters(eligible, filters, node_mask, panel)) {
                return std::nullopt;
            }
            if (eligible.device() != screen_positions.device()) {
                eligible = eligible.to(screen_positions.device());
            }
            positions = screen_positions.clone();
            positions.masked_fill_(eligible.logical_not().unsqueeze(1), std::numeric_limits<float>::infinity());
        }

        const auto hovered_result = pickProjectedGaussian(positions, cursor_pos);
        if (!hovered_result || *hovered_result < 0 || static_cast<size_t>(*hovered_result) >= total) {
            return std::nullopt;
        }
        const int hovered_id = *hovered_result;

        // Positions that do not line up with the selection rows cannot be filtered ahead
        // of the pick, so the picked row is checked on its own.
        if (!filter_first) {
            auto candidate = core::Tensor::zeros({total}, core::Device::CUDA, core::DataType::Bool);
            rendering::set_selection_element(candidate.ptr<bool>(), hovered_id, true);
            if (!applyFilters(candidate, filters, node_mask, panel) || !selectionElement(candidate, hovered_id)) {
                return std::nullopt;
            }
        }
        return hovered_id;
    }

    core::Tensor& SelectionService::resetBoolScratchBuffer(core::Tensor& buffer, const size_t size) {
        const bool needs_realloc = !buffer.is_valid() ||
                                   buffer.device() != core::Device::CUDA ||
                                   buffer.dtype() != core::DataType::Bool ||
                                   buffer.numel() != size;
        if (needs_realloc) {
            buffer = core::Tensor::zeros({size}, core::Device::CUDA, core::DataType::Bool);
            return buffer;
        }

        buffer.fill_(0.0f, buffer.stream());
        return buffer;
    }

    bool SelectionService::buildInteractiveBrushPreviewIncremental() {
        LOG_TIMER("SelectionService::buildInteractiveBrushPreviewIncremental");
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Brush || !scene_manager_ || !rendering_manager_) {
            return false;
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0 || session.points.empty()) {
            return false;
        }

        const bool needs_working_realloc =
            !session.working_selection.is_valid() ||
            session.working_selection.device() != core::Device::CUDA ||
            session.working_selection.dtype() != core::DataType::Bool ||
            session.working_selection.numel() != total;
        const std::optional<SplitViewPanelId> panel =
            session.viewport_context ? std::optional{session.viewport_context->panel} : std::nullopt;
        const auto node_mask = effectiveNodeMaskForPanel(session.filters.restrict_to_selected_nodes, panel);
        const bool node_scope_changed =
            session.preview_brush_point_count > 0 &&
            node_mask != session.live_preview_node_mask;
        if (needs_working_realloc) {
            session.working_selection = core::Tensor::zeros({total}, core::Device::CUDA, core::DataType::Bool);
            session.preview_brush_point_count = 0;
        } else if (session.preview_brush_point_count > session.points.size() || node_scope_changed) {
            session.working_selection.zero_();
            session.preview_brush_point_count = 0;
        }

        if (session.preview_brush_point_count == session.points.size()) {
            return session.preview_brush_point_count > 0;
        }

        const size_t first_point =
            (session.preview_brush_point_count == 0) ? 0 : (session.preview_brush_point_count - 1);
        if (first_point >= session.points.size()) {
            return session.preview_brush_point_count > 0;
        }

        std::vector<glm::vec2> delta_points;
        delta_points.reserve(session.points.size() - first_point);
        delta_points.insert(delta_points.end(), session.points.begin() + static_cast<std::ptrdiff_t>(first_point),
                            session.points.end());

        const bool needs_delta_realloc =
            !session.live_delta_selection.is_valid() ||
            session.live_delta_selection.device() != core::Device::CUDA ||
            session.live_delta_selection.dtype() != core::DataType::Bool ||
            session.live_delta_selection.numel() != total;
        if (needs_delta_realloc) {
            session.live_delta_selection = core::Tensor::zeros({total}, core::Device::CUDA, core::DataType::Bool);
        }
        auto& delta_selection = session.live_delta_selection;
        delta_selection.fill_(0.0f, delta_selection.stream());
        {
            LOG_TIMER("SelectionService::buildInteractiveBrushPreviewIncremental.brush_delta");
            if (!buildBrushSelection(delta_points, session.brush_radius, delta_selection)) {
                return session.preview_brush_point_count > 0;
            }
        }

        {
            LOG_TIMER("SelectionService::buildInteractiveBrushPreviewIncremental.applyFilters");
            if (!applyFilters(delta_selection, session.filters, node_mask, panel)) {
                return session.preview_brush_point_count > 0;
            }
        }

        if (session.preview_brush_point_count == 0) {
            LOG_TIMER("SelectionService::buildInteractiveBrushPreviewIncremental.copy_initial");
            session.working_selection.copy_from(delta_selection);
        } else {
            LOG_TIMER("SelectionService::buildInteractiveBrushPreviewIncremental.merge");
            rendering::merge_selection_mask_or(session.working_selection, delta_selection);
        }

        session.preview_brush_point_count = session.points.size();
        session.live_preview_node_mask = node_mask;
        return true;
    }

    std::optional<SelectionService::ViewportInfo> SelectionService::resolveViewportInfo() const {
        const auto context = resolveViewerViewportContext();
        if (!context || !context->info.valid()) {
            return std::nullopt;
        }
        return context->info;
    }

    bool SelectionService::buildSelectionMaskForInteractiveSession(core::Tensor& selection_out,
                                                                   const bool include_polygon_cursor,
                                                                   int* const picked_ring_id_out) {
        LOG_TIMER("SelectionService::buildSelectionMaskForInteractiveSession");
        if (picked_ring_id_out) {
            *picked_ring_id_out = -1;
        }
        auto& session = interactive_selection_;
        if (!session.active || !scene_manager_ || !rendering_manager_) {
            return false;
        }

        const size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return false;
        }

        // Preview and commit resolve the same filters.
        syncInteractiveFilterState();

        bool success = false;
        switch (session.shape) {
        case SelectionShape::Brush:
            success = buildInteractiveBrushPreviewIncremental();
            success = success && session.preview_brush_point_count == session.points.size() &&
                      session.working_selection.is_valid() && session.working_selection.numel() == total;
            if (success) {
                selection_out = session.working_selection;
            }
            break;
        case SelectionShape::Rectangle:
            selection_out = resetBoolScratchBuffer(session.working_selection, total);
            success = buildRectangleSelection(session.start_pos, session.cursor_pos, selection_out);
            break;
        case SelectionShape::Polygon: {
            selection_out = resetBoolScratchBuffer(session.working_selection, total);
            if (!session.polygon_world_points.empty()) {
                success = buildWorldPolygonSelection(session.polygon_world_points, selection_out);
            } else {
                const auto polygon_points = include_polygon_cursor ? getPolygonPreviewPoints() : session.points;
                success = buildPolygonSelection(polygon_points, selection_out);
            }
            break;
        }
        case SelectionShape::Lasso:
            selection_out = resetBoolScratchBuffer(session.working_selection, total);
            success = buildPolygonSelection(session.points, selection_out);
            break;
        case SelectionShape::Rings: {
            if (!session.working_selection.is_valid() || session.working_selection.numel() != total) {
                (void)resetBoolScratchBuffer(session.working_selection, total);
                session.ring_has_hit = false;
                session.ring_filters_stale = true;
                session.ring_processed_sample_count = 0;
            }
            if (session.ring_filters_stale) {
                if (!replayInteractiveRingSamples(session.working_selection)) {
                    return false;
                }
                session.ring_processed_sample_count = session.ring_samples.size();
                // Determining whether an accumulated GPU mask is empty would add a host
                // round trip. Publishing an empty preview mask is harmless.
                session.ring_has_hit = true;
                session.ring_filters_stale = false;
            }

            int picked_ring_id = -1;
            const std::size_t pending_begin = session.ring_processed_sample_count;
            const std::size_t pending_end = session.ring_samples.size();
            if (pending_begin < pending_end) {
                if (!evaluateInteractiveRingSamples(
                        pending_begin, pending_end, session.working_selection, false,
                        picked_ring_id_out ? &picked_ring_id : nullptr)) {
                    return false;
                }
                session.ring_processed_sample_count = pending_end;
                session.ring_has_hit = true;
            } else if (testing_hovered_gaussian_id_.has_value() || picked_ring_id_out) {
                auto& hit = resetBoolScratchBuffer(session.live_delta_selection, total);
                if (buildRingSelection(session.cursor_pos, hit, true, false, &picked_ring_id) && picked_ring_id >= 0) {
                    rendering::merge_selection_mask_or(session.working_selection, hit);
                    session.ring_has_hit = true;
                }
            }
            if (picked_ring_id_out) {
                *picked_ring_id_out = picked_ring_id;
            }
            selection_out = session.working_selection;
            // A stroke that only touched filtered rings still completes, with nothing
            // selected, like any other shape whose rows the filters all rejected.
            success = !session.ring_samples.empty();
            break;
        }
        case SelectionShape::Box:
        case SelectionShape::Sphere:
            selection_out = resetBoolScratchBuffer(session.working_selection, total);
            if (const auto geometry = buildInteractiveVolumeGeometry()) {
                success = buildVolumeSelection(*geometry, selection_out);
            }
            break;
        }

        if (!success) {
            return false;
        }

        if (session.shape == SelectionShape::Rings) {
            return true;
        }
        const std::optional<SplitViewPanelId> panel =
            session.viewport_context ? std::optional{session.viewport_context->panel} : std::nullopt;
        return applyFilters(selection_out, session.filters,
                            effectiveNodeMaskForPanel(session.filters.restrict_to_selected_nodes, panel),
                            panel);
    }

    bool SelectionService::buildBrushSelection(const std::vector<glm::vec2>& points, const float radius,
                                               core::Tensor& selection_out, const ViewerViewportContext* context) const {
        LOG_TIMER("SelectionService::buildBrushSelection");
        if (points.empty()) {
            return false;
        }

        const bool command = context != nullptr;
        if (!context && interactive_selection_.viewport_context) {
            context = &*interactive_selection_.viewport_context;
        }
        if (!scene_manager_ || !rendering_manager_ || !context ||
            !context->info.valid() || !context->viewport) {
            return false;
        }
        const auto& info = context->info;

        const auto primitives = buildBrushPrimitives(points, radius, info);
        if (primitives.empty()) {
            return false;
        }
        if (!testing_screen_positions_ && !testing_viewport_) {
            if (auto selection = tryBuildVksplatSelectionMask(
                    scene_manager_, rendering_manager_, context->frame_view, context->equirectangular,
                    RenderingManager::VksplatSelectionMaskShape::Brush, primitives,
                    nullptr, std::nullopt, nullptr, context->panel);
                selection && (command ? (selection_out = std::move(selection->mask), true)
                                      : copySelectionIfSameSize(selection->mask, selection_out))) {
                return true;
            }
        }

        const auto screen_positions = getScreenPositionsForContext(*context);
        if (!screen_positions || !screen_positions->is_valid()) {
            return false;
        }
        if (command) {
            selection_out = resetBoolScratchBuffer(command_selection_buffer_, screen_positions->size(0));
        } else if (screen_positions->size(0) != selection_out.numel()) {
            return false;
        }

        const float scale_x = static_cast<float>(info.render_width) / info.width;
        const float scaled_radius = radius * scale_x;
        constexpr float STEP_FACTOR = 0.5f;
        constexpr int MAX_BRUSH_STEPS = 128;

        for (size_t i = 0; i < points.size(); ++i) {
            const glm::vec2 from = (i == 0) ? points[i] : points[i - 1];
            const glm::vec2 to = points[i];
            const glm::vec2 delta = to - from;
            const float step_spacing = std::max(radius * STEP_FACTOR, 1.0f);
            const int num_steps = std::min(
                MAX_BRUSH_STEPS,
                std::max(1, static_cast<int>(std::ceil(glm::length(delta) / step_spacing))));
            for (int step = 0; step < num_steps; ++step) {
                const float t = (num_steps == 1) ? 1.0f
                                                 : static_cast<float>(step + 1) / static_cast<float>(num_steps);
                const glm::vec2 sample = from + delta * t;
                const auto render = screenToRender(sample, info);
                rendering::brush_select_tensor(*screen_positions, render.x, render.y, scaled_radius, selection_out);
            }
        }

        return true;
    }

    bool SelectionService::buildRectangleSelection(const glm::vec2 start, const glm::vec2 end,
                                                   core::Tensor& selection_out, const ViewerViewportContext* context) const {
        LOG_TIMER("SelectionService::buildRectangleSelection");
        const bool command = context != nullptr;
        if (!context && interactive_selection_.viewport_context) {
            context = &*interactive_selection_.viewport_context;
        }
        if (!scene_manager_ || !rendering_manager_ || !context ||
            !context->info.valid() || !context->viewport) {
            return false;
        }
        const auto& info = context->info;

        const auto render_start = screenToRender(start, info);
        const auto render_end = screenToRender(end, info);
        const std::vector<glm::vec4> primitives{{
            std::min(render_start.x, render_end.x),
            std::min(render_start.y, render_end.y),
            std::max(render_start.x, render_end.x),
            std::max(render_start.y, render_end.y),
        }};
        if (!testing_screen_positions_ && !testing_viewport_) {
            if (auto selection = tryBuildVksplatSelectionMask(
                    scene_manager_, rendering_manager_, context->frame_view, context->equirectangular,
                    RenderingManager::VksplatSelectionMaskShape::Rectangle, primitives,
                    nullptr, std::nullopt, nullptr, context->panel);
                selection && (command ? (selection_out = std::move(selection->mask), true)
                                      : copySelectionIfSameSize(selection->mask, selection_out))) {
                return true;
            }
        }

        const auto screen_positions = getScreenPositionsForContext(*context);
        if (!screen_positions || !screen_positions->is_valid()) {
            return false;
        }
        if (command) {
            selection_out = resetBoolScratchBuffer(command_selection_buffer_, screen_positions->size(0));
        } else if (screen_positions->size(0) != selection_out.numel()) {
            return false;
        }

        rendering::rect_select_tensor(*screen_positions,
                                      std::min(render_start.x, render_end.x),
                                      std::min(render_start.y, render_end.y),
                                      std::max(render_start.x, render_end.x),
                                      std::max(render_start.y, render_end.y),
                                      selection_out);
        return true;
    }

    bool SelectionService::buildPolygonSelection(const std::vector<glm::vec2>& points,
                                                 core::Tensor& selection_out, const ViewerViewportContext* context) const {
        LOG_TIMER("SelectionService::buildPolygonSelection");
        if (points.size() < 3) {
            return false;
        }

        const bool command = context != nullptr;
        if (!context && interactive_selection_.viewport_context) {
            context = &*interactive_selection_.viewport_context;
        }
        if (!scene_manager_ || !rendering_manager_ || !context ||
            !context->info.valid() || !context->viewport) {
            return false;
        }
        const auto& info = context->info;

        std::vector<glm::vec2> render_points;
        render_points.reserve(points.size());
        for (const auto& point : points) {
            render_points.push_back(screenToRender(point, info));
        }

        if (!testing_screen_positions_ && !testing_viewport_) {
            if (auto selection = tryBuildVksplatPolygonSelectionMask(
                    scene_manager_, rendering_manager_, context->frame_view,
                    context->equirectangular, render_points, context->panel);
                selection && (command ? (selection_out = std::move(selection->mask), true)
                                      : copySelectionIfSameSize(selection->mask, selection_out))) {
                return true;
            }
        }

        const auto screen_positions = getScreenPositionsForContext(*context);
        if (!screen_positions || !screen_positions->is_valid()) {
            return false;
        }
        if (command) {
            selection_out = resetBoolScratchBuffer(command_selection_buffer_, screen_positions->size(0));
        } else if (screen_positions->size(0) != selection_out.numel()) {
            return false;
        }

        auto& polygon =
            uploadFloat2PointsToBuffer(render_points, polygon_vertex_host_buffer_, polygon_vertex_device_buffer_);
        rendering::polygon_select_tensor(*screen_positions, polygon, selection_out);
        return true;
    }

    bool SelectionService::buildWorldPolygonSelection(const std::vector<glm::vec3>& world_points,
                                                      core::Tensor& selection_out) const {
        LOG_TIMER("SelectionService::buildWorldPolygonSelection");
        if (world_points.size() < 3) {
            return false;
        }

        const auto& session = interactive_selection_;
        if (!scene_manager_ || !rendering_manager_ || !session.viewport_context ||
            !session.viewport_context->viewport || !session.viewport_context->info.valid()) {
            return false;
        }

        std::vector<glm::vec2> render_points;
        render_points.reserve(world_points.size());
        for (const auto& wp : world_points) {
            const auto projected = projectWorldPointForFrame(
                session.viewport_context->frame_view, wp);
            if (!projected) {
                return false;
            }
            render_points.emplace_back(projected->x, projected->y);
        }

        if (!testing_screen_positions_ && !testing_viewport_) {
            if (auto selection = tryBuildVksplatPolygonSelectionMask(
                    scene_manager_, rendering_manager_, session.viewport_context->frame_view,
                    session.viewport_context->equirectangular, render_points,
                    session.viewport_context->panel);
                selection && copySelectionIfSameSize(selection->mask, selection_out)) {
                return true;
            }
        }

        const auto screen_positions = getScreenPositionsForContext(*session.viewport_context);
        if (!screen_positions || !screen_positions->is_valid() || screen_positions->size(0) != selection_out.numel()) {
            return false;
        }

        auto& polygon =
            uploadFloat2PointsToBuffer(render_points, polygon_vertex_host_buffer_, polygon_vertex_device_buffer_);
        rendering::polygon_select_tensor(*screen_positions, polygon, selection_out);
        return true;
    }

    void SelectionService::rememberInteractiveRingSample(const glm::vec2 cursor_pos) {
        auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Rings || !rendering_manager_ ||
            !session.viewport_context || !session.viewport_context->valid()) {
            return;
        }

        const auto& viewport_context = *session.viewport_context;
        const auto& info = viewport_context.info;
        const auto& frame = viewport_context.frame_view;
        const std::optional<SplitViewPanelId> panel = viewport_context.panel;
        const std::size_t context_key = ringQueryContextKey(frame, viewport_context.equirectangular, panel);

        std::size_t context_index = session.ring_query_contexts.size();
        for (std::size_t i = 0; i < session.ring_query_contexts.size(); ++i) {
            const auto& candidate = session.ring_query_contexts[i];
            if (candidate.key == context_key &&
                candidate.panel == panel &&
                candidate.equirectangular == viewport_context.equirectangular &&
                sameRingQueryProjection(candidate.frame, frame)) {
                context_index = i;
                break;
            }
        }
        if (context_index == session.ring_query_contexts.size()) {
            if (context_index > std::numeric_limits<std::uint32_t>::max()) {
                return;
            }
            session.ring_query_contexts.push_back({
                .frame = frame,
                .panel = panel,
                .equirectangular = viewport_context.equirectangular,
                .key = context_key,
            });
        }

        const glm::vec2 render_position = screenToRender(cursor_pos, info);
        if (!std::isfinite(render_position.x) || !std::isfinite(render_position.y)) {
            return;
        }
        const float render_padding =
            RING_PICK_PADDING_PX * (static_cast<float>(info.render_width) / info.width);
        InteractiveSelectionState::RingStrokeSample sample{
            .render_position = render_position,
            .padding = render_padding,
            .context_index = static_cast<std::uint32_t>(context_index),
        };
        if (session.ring_sample_keys.insert(sample).second) {
            session.ring_samples.push_back(std::move(sample));
        }
    }

    bool SelectionService::evaluateInteractiveRingSamples(const std::size_t first_sample,
                                                          const std::size_t end_sample,
                                                          core::Tensor& selection_out,
                                                          const bool replace_output,
                                                          int* const last_picked_ring_id_out) {
        if (last_picked_ring_id_out) {
            *last_picked_ring_id_out = -1;
        }
        auto& session = interactive_selection_;
        if (!scene_manager_ || !rendering_manager_ || first_sample >= end_sample ||
            end_sample > session.ring_samples.size() || session.ring_query_contexts.empty()) {
            return false;
        }

        const std::size_t total = activeSelectionGaussianCount(scene_manager_);
        if (total == 0) {
            return false;
        }

        if (testing_hovered_gaussian_id_.has_value()) {
            auto& hit = resetBoolScratchBuffer(session.live_delta_selection, total);
            int picked_ring_id = -1;
            const bool ok = buildRingSelection(session.cursor_pos, hit, false, false, &picked_ring_id);
            if (!ok) {
                return false;
            }
            if (replace_output) {
                selection_out = resetBoolScratchBuffer(session.working_selection, total);
            }
            if (picked_ring_id >= 0) {
                rendering::merge_selection_mask_or(selection_out, hit);
            }
            if (last_picked_ring_id_out) {
                *last_picked_ring_id_out = picked_ring_id;
            }
            return true;
        }

        const std::size_t context_count = session.ring_query_contexts.size();
        for (std::size_t i = first_sample; i < end_sample; ++i) {
            if (session.ring_samples[i].context_index >= context_count) {
                return false;
            }
        }

        const auto settings = rendering_manager_->getSettings();
        const auto view_volume = depthFilterVolume(session.filters, settings);
        auto accumulated = core::Tensor::zeros({total}, core::Device::CUDA, core::DataType::Bool);

        if (!testing_screen_positions_ && !testing_viewport_) {
            bool exact_query_available = true;
            const std::size_t batch_end = last_picked_ring_id_out ? (end_sample - 1) : end_sample;
            std::vector<std::vector<glm::vec4>> primitives_by_context(context_count);
            for (std::size_t i = first_sample; i < batch_end; ++i) {
                const auto& sample = session.ring_samples[i];
                primitives_by_context[sample.context_index].emplace_back(
                    sample.render_position.x, sample.render_position.y, sample.padding, 0.0f);
            }
            for (std::size_t context_index = 0; context_index < context_count; ++context_index) {
                const auto& primitives = primitives_by_context[context_index];
                if (primitives.empty()) {
                    continue;
                }
                const auto& context = session.ring_query_contexts[context_index];
                const auto node_mask = effectiveNodeMaskForPanel(
                    session.filters.restrict_to_selected_nodes, context.panel);
                const auto eligibility = ringEligibilityMask(
                    session.filters, node_mask, total, context.panel);
                if (!eligibility) {
                    return false;
                }
                for (std::size_t first = 0; first < primitives.size(); first += RING_REPLAY_PRIMITIVES_PER_BATCH) {
                    const std::size_t count = std::min(RING_REPLAY_PRIMITIVES_PER_BATCH, primitives.size() - first);
                    std::vector<glm::vec4> batch(
                        primitives.begin() + static_cast<std::ptrdiff_t>(first),
                        primitives.begin() + static_cast<std::ptrdiff_t>(first + count));
                    auto candidate = tryBuildVksplatSelectionMask(
                        scene_manager_, rendering_manager_, context.frame, context.equirectangular,
                        RenderingManager::VksplatSelectionMaskShape::Ring, batch, nullptr,
                        view_volume, *eligibility, context.panel);
                    if (!candidate || !candidate->mask.is_valid() || candidate->mask.numel() != total) {
                        exact_query_available = false;
                        break;
                    }
                    rendering::merge_selection_mask_or(accumulated, candidate->mask);
                }
                if (!exact_query_available) {
                    break;
                }
            }
            if (exact_query_available && last_picked_ring_id_out) {
                const auto& final_sample = session.ring_samples[end_sample - 1];
                const auto& context = session.ring_query_contexts[final_sample.context_index];
                const auto node_mask = effectiveNodeMaskForPanel(
                    session.filters.restrict_to_selected_nodes, context.panel);
                const auto eligibility = ringEligibilityMask(
                    session.filters, node_mask, total, context.panel);
                if (!eligibility) {
                    return false;
                }
                const std::vector<glm::vec4> single{{
                    final_sample.render_position.x,
                    final_sample.render_position.y,
                    final_sample.padding,
                    0.0f,
                }};
                std::uint32_t picked_ring_id = std::numeric_limits<std::uint32_t>::max();
                auto candidate = tryBuildVksplatSelectionMask(
                    scene_manager_, rendering_manager_, context.frame, context.equirectangular,
                    RenderingManager::VksplatSelectionMaskShape::Ring, single, &picked_ring_id,
                    view_volume, *eligibility, context.panel);
                if (!candidate || !candidate->mask.is_valid() || candidate->mask.numel() != total) {
                    exact_query_available = false;
                } else {
                    if (candidate->exact_ring == RenderingManager::ExactRingStatus::Hit &&
                        picked_ring_id < total) {
                        *last_picked_ring_id_out = static_cast<int>(picked_ring_id);
                    }
                    rendering::merge_selection_mask_or(accumulated, candidate->mask);
                }
            }
            if (exact_query_available) {
                if (replace_output) {
                    selection_out = std::move(accumulated);
                } else {
                    rendering::merge_selection_mask_or(selection_out, accumulated);
                }
                return true;
            }
        }

        accumulated.zero_();
        std::vector<bool> context_used(context_count, false);
        for (std::size_t i = first_sample; i < end_sample; ++i) {
            context_used[session.ring_samples[i].context_index] = true;
        }
        std::vector<std::shared_ptr<core::Tensor>> positions_by_context(context_count);
        if (testing_screen_positions_ && testing_screen_positions_->is_valid()) {
            for (std::size_t context_index = 0; context_index < context_count; ++context_index) {
                if (context_used[context_index]) {
                    positions_by_context[context_index] = testing_screen_positions_;
                }
            }
        } else {
            auto render_lock = acquireLiveModelRenderLock(scene_manager_);
            for (std::size_t context_index = 0; context_index < context_count; ++context_index) {
                if (!context_used[context_index]) {
                    continue;
                }
                const auto& context = session.ring_query_contexts[context_index];
                auto scene_state = rendering_manager_->buildSelectionRenderState(
                    *scene_manager_, true, context.panel);
                if (!scene_state.combined_model || scene_state.combined_model->size() == 0) {
                    return false;
                }
                if (!RenderingManager::validateSelectionTransformMapping(scene_state)) {
                    return false;
                }
                positions_by_context[context_index] = projectGaussianScreenPositions(
                    *scene_state.combined_model, context.frame, context.equirectangular,
                    {.model_transforms = &scene_state.model_transforms,
                     .transform_indices = scene_state.transform_indices,
                     .node_visibility_mask = scene_state.node_visibility_mask});
                const auto& positions = positions_by_context[context_index];
                if (!positions || !positions->is_valid()) {
                    return false;
                }
            }
        }
        for (std::size_t i = first_sample; i < end_sample; ++i) {
            const auto& sample = session.ring_samples[i];
            const auto& context = session.ring_query_contexts[sample.context_index];
            const auto& positions = positions_by_context[sample.context_index];
            const auto hovered = pickHoveredGaussianIdFromScreenPositions(
                *positions, sample.render_position, session.filters, context.panel);
            if (hovered && *hovered >= 0 && static_cast<std::size_t>(*hovered) < total) {
                rendering::set_selection_element(accumulated.ptr<bool>(), *hovered, true);
                if (last_picked_ring_id_out && i + 1 == end_sample) {
                    *last_picked_ring_id_out = *hovered;
                }
            }
        }
        if (replace_output) {
            selection_out = std::move(accumulated);
        } else {
            rendering::merge_selection_mask_or(selection_out, accumulated);
        }
        return true;
    }

    bool SelectionService::replayInteractiveRingSamples(core::Tensor& selection_out) {
        return evaluateInteractiveRingSamples(
            0, interactive_selection_.ring_samples.size(), selection_out, true, nullptr);
    }

    bool SelectionService::buildRingSelection(const glm::vec2 cursor_pos, core::Tensor& selection_out,
                                              const bool try_exact_ring_pick,
                                              const bool require_exact_ring_hit,
                                              int* const picked_ring_id_out) const {
        if (picked_ring_id_out) {
            *picked_ring_id_out = -1;
        }
        if (!rendering_manager_) {
            return false;
        }

        const auto& session = interactive_selection_;
        const std::optional<SplitViewPanelId> panel =
            session.viewport_context ? std::optional{session.viewport_context->panel} : std::nullopt;
        int hovered_id = testing_hovered_gaussian_id_.value_or(-1);
        if (hovered_id >= 0 && static_cast<size_t>(hovered_id) < selection_out.numel()) {
            rendering::set_selection_element(selection_out.ptr<bool>(), hovered_id, true);
            if (!applyFilters(selection_out, session.filters,
                              effectiveNodeMaskForPanel(session.filters.restrict_to_selected_nodes, panel),
                              panel) ||
                !selectionElement(selection_out, hovered_id)) {
                return !require_exact_ring_hit;
            }
            if (picked_ring_id_out) {
                *picked_ring_id_out = hovered_id;
            }
            return true;
        }

        if (try_exact_ring_pick &&
            scene_manager_ &&
            session.viewport_context &&
            session.viewport_context->info.valid() &&
            session.viewport_context->viewport &&
            !testing_screen_positions_ &&
            !testing_viewport_) {
            if (const auto exact_hit =
                    buildRingSelectionForContext(*session.viewport_context, cursor_pos, session.filters,
                                                 selection_out, picked_ring_id_out)) {
                return *exact_hit || !require_exact_ring_hit;
            }
        }

        if (!session.viewport_context) {
            return false;
        }
        hovered_id =
            renderHoveredGaussianIdForViewerContext(*session.viewport_context, cursor_pos, session.filters)
                .value_or(-1);
        if (hovered_id < 0 || static_cast<size_t>(hovered_id) >= selection_out.numel()) {
            return !require_exact_ring_hit;
        }

        rendering::set_selection_element(selection_out.ptr<bool>(), hovered_id, true);
        if (picked_ring_id_out) {
            *picked_ring_id_out = hovered_id;
        }
        return true;
    }

    std::optional<bool> SelectionService::buildRingSelectionForContext(const ViewerViewportContext& context,
                                                                       const glm::vec2 cursor_pos,
                                                                       const SelectionFilterState& filters,
                                                                       core::Tensor& selection_out,
                                                                       int* const picked_ring_id_out) const {
        if (picked_ring_id_out) {
            *picked_ring_id_out = -1;
        }
        if (!scene_manager_ || !rendering_manager_ || !context.info.valid() || !context.viewport) {
            return std::nullopt;
        }

        const auto& info = context.info;
        const auto settings = rendering_manager_->getSettings();
        const auto render_cursor = screenToRender(cursor_pos, info);
        const float render_padding = RING_PICK_PADDING_PX * (static_cast<float>(info.render_width) / info.width);
        const std::vector<glm::vec4> primitives{{render_cursor.x, render_cursor.y, render_padding, 0.0f}};
        std::uint32_t picked_ring_id = std::numeric_limits<std::uint32_t>::max();
        const auto node_mask = effectiveNodeMaskForPanel(filters.restrict_to_selected_nodes, context.panel);
        const auto eligibility =
            ringEligibilityMask(filters, node_mask, selection_out.numel(), context.panel);
        if (!eligibility) {
            return false;
        }
        if (auto selection = tryBuildVksplatSelectionMask(
                scene_manager_, rendering_manager_, context.frame_view, context.equirectangular,
                RenderingManager::VksplatSelectionMaskShape::Ring, primitives, &picked_ring_id,
                depthFilterVolume(filters, settings), *eligibility, context.panel);
            selection && copySelectionIfSameSize(selection->mask, selection_out)) {
            if (selection->exact_ring == RenderingManager::ExactRingStatus::Hit &&
                picked_ring_id < selection_out.numel() &&
                picked_ring_id_out) {
                *picked_ring_id_out = static_cast<int>(picked_ring_id);
            }
            return selection->exact_ring == RenderingManager::ExactRingStatus::Hit;
        }
        return std::nullopt;
    }

    std::optional<SelectionService::InteractiveVolumeGeometry>
    SelectionService::buildInteractiveVolumeGeometry() const {
        const auto& session = interactive_selection_;
        if (!rendering_manager_ || !session.active ||
            (session.shape != SelectionShape::Box && session.shape != SelectionShape::Sphere) ||
            !session.viewport_context || !session.viewport_context->viewport ||
            !session.viewport_context->info.valid()) {
            return std::nullopt;
        }

        if (!session.volume_center_world) {
            return std::nullopt;
        }
        const glm::vec3 center_world = *session.volume_center_world;

        const auto& info = session.viewport_context->info;
        const auto& frame = session.viewport_context->frame_view;
        const auto render_point = screenToRender(session.cursor_pos, info);
        const glm::vec3 forward = rendering::cameraForward(frame.rotation);
        // Depth along the view axis. In a parallel projection it is signed: a center at or
        // behind the eye plane is drawn and dragged like any other.
        float depth = glm::dot(center_world - frame.translation, forward);
        if (!rendering::isValidViewDepth(depth, frame.orthographic)) {
            depth = glm::length(center_world - frame.translation);
        }
        if (!rendering::isValidViewDepth(depth, frame.orthographic)) {
            return std::nullopt;
        }

        const glm::vec3 drag_world = frame.unprojectRasterPixel(render_point, depth);
        if (!Viewport::isValidWorldPosition(drag_world)) {
            return std::nullopt;
        }

        const float drag_radius = glm::length(drag_world - center_world);
        if (!std::isfinite(drag_radius)) {
            return std::nullopt;
        }
        const float radius = std::max(drag_radius, MIN_VOLUME_SELECTION_RADIUS);

        glm::mat4 transform(1.0f);
        transform[3] = glm::vec4(center_world, 1.0f);

        InteractiveVolumeGeometry geometry;
        geometry.center_world = center_world;
        geometry.radius = radius;
        geometry.visualizer_transform = transform;
        geometry.box_min = glm::vec3(-radius);
        geometry.box_max = glm::vec3(radius);
        geometry.ellipsoid_radii = glm::vec3(radius);
        return geometry;
    }

    bool SelectionService::buildVolumeSelection(const InteractiveVolumeGeometry& geometry,
                                                core::Tensor& selection_out) const {
        const auto& session = interactive_selection_;
        if (!selection_out.is_valid() ||
            (session.shape != SelectionShape::Box && session.shape != SelectionShape::Sphere)) {
            return false;
        }

        selection_out.fill_(1.0f, selection_out.stream());

        const glm::mat4 world_to_volume = glm::inverse(geometry.visualizer_transform);
        const float* const transform_ptr = glm::value_ptr(world_to_volume);
        const auto transform =
            core::Tensor::from_vector(std::vector<float>(transform_ptr, transform_ptr + 16), {4, 4});

        if (session.shape == SelectionShape::Box) {
            const auto box_min = core::Tensor::from_vector(
                {geometry.box_min.x, geometry.box_min.y, geometry.box_min.z}, {3});
            const auto box_max = core::Tensor::from_vector(
                {geometry.box_max.x, geometry.box_max.y, geometry.box_max.z}, {3});
            applyCropFilter(selection_out, &transform, &box_min, &box_max, nullptr, nullptr, false);
        } else {
            const auto radii = core::Tensor::from_vector(
                {geometry.ellipsoid_radii.x, geometry.ellipsoid_radii.y, geometry.ellipsoid_radii.z}, {3});
            applyCropFilter(selection_out, nullptr, nullptr, nullptr, &transform, &radii, false);
        }

        return true;
    }

    void SelectionService::publishInteractiveVolumeGeometry(const InteractiveVolumeGeometry& geometry) const {
        const auto& session = interactive_selection_;
        if (session.shape != SelectionShape::Box && session.shape != SelectionShape::Sphere) {
            return;
        }

        if (auto* const gui = services().guiOrNull()) {
            const auto mode = session.shape == SelectionShape::Sphere
                                  ? SelectionSubMode::Sphere
                                  : SelectionSubMode::Box;
            gui->gizmo().setSelectionVolumeFromDrag(mode,
                                                    session.mode,
                                                    session.generation,
                                                    geometry.center_world,
                                                    geometry.radius);
            return;
        }

        if (!rendering_manager_) {
            return;
        }

        if (session.shape == SelectionShape::Box) {
            rendering_manager_->setCropboxGizmoState(
                true, geometry.box_min, geometry.box_max, geometry.visualizer_transform, false, -1, core::NULL_NODE);
            rendering_manager_->setEllipsoidGizmoActive(false);
        } else {
            rendering_manager_->setEllipsoidGizmoState(
                true, geometry.ellipsoid_radii, geometry.visualizer_transform, false, -1, core::NULL_NODE);
            rendering_manager_->setCropboxGizmoActive(false);
        }
        rendering_manager_->markDirty(DirtyFlag::SPLATS | DirtyFlag::OVERLAY, lfs::vis::FrameReason::SceneChange);
    }

    std::vector<glm::vec2> SelectionService::getPolygonPreviewPoints() const {
        const auto& session = interactive_selection_;
        std::vector<glm::vec2> preview_points = session.points;
        if (!session.active || session.shape != SelectionShape::Polygon || session.polygon_closed) {
            return preview_points;
        }

        if (preview_points.empty()) {
            preview_points.push_back(session.cursor_pos);
            return preview_points;
        }

        glm::vec2 close_anchor = preview_points.front();
        if (const auto projected = resolveInteractivePolygonDisplayPoint(0)) {
            close_anchor = *projected;
        }

        const bool can_preview_close = preview_points.size() >= 3 &&
                                       glm::distance(close_anchor, session.cursor_pos) < POLYGON_CLOSE_DISTANCE_PX;
        if (!can_preview_close &&
            glm::distance(preview_points.back(), session.cursor_pos) > POLYGON_CURSOR_APPEND_EPSILON_PX) {
            preview_points.push_back(session.cursor_pos);
        }
        return preview_points;
    }

    std::optional<glm::vec2> SelectionService::resolveInteractivePolygonDisplayPoint(const size_t index) const {
        const auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon || index >= session.points.size()) {
            return std::nullopt;
        }

        if (index < session.polygon_world_points.size()) {
            if (const auto projected = projectInteractivePolygonWorldPoint(session.polygon_world_points[index])) {
                return projected;
            }
        }

        return session.points[index];
    }

    int SelectionService::findInteractivePolygonVertexAt(const glm::vec2 screen_point) const {
        const auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon) {
            return -1;
        }

        const float radius_sq = POLYGON_VERTEX_HIT_RADIUS_PX * POLYGON_VERTEX_HIT_RADIUS_PX;
        for (size_t i = 0; i < session.points.size(); ++i) {
            if (const auto vertex = resolveInteractivePolygonDisplayPoint(i)) {
                const glm::vec2 delta = screen_point - *vertex;
                if (glm::dot(delta, delta) <= radius_sq) {
                    return static_cast<int>(i);
                }
            }
        }
        return -1;
    }

    int SelectionService::findInteractivePolygonEdgeAt(const glm::vec2 screen_point) const {
        const auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon || !session.polygon_closed ||
            session.points.size() < 3) {
            return -1;
        }

        const float edge_radius_sq = POLYGON_EDGE_HIT_RADIUS_PX * POLYGON_EDGE_HIT_RADIUS_PX;
        const float vertex_radius_sq = POLYGON_VERTEX_HIT_RADIUS_PX * POLYGON_VERTEX_HIT_RADIUS_PX;
        float best_distance_sq = edge_radius_sq;
        int best_edge = -1;

        for (size_t i = 0; i < session.points.size(); ++i) {
            const size_t next = (i + 1) % session.points.size();
            const auto start = resolveInteractivePolygonDisplayPoint(i);
            const auto end = resolveInteractivePolygonDisplayPoint(next);
            if (!start || !end) {
                continue;
            }

            if (glm::dot(screen_point - *start, screen_point - *start) <= vertex_radius_sq ||
                glm::dot(screen_point - *end, screen_point - *end) <= vertex_radius_sq) {
                continue;
            }

            float t = 0.0f;
            const float distance_sq = distanceSquaredToSegment(screen_point, *start, *end, &t);
            if (distance_sq <= best_distance_sq && t > 0.0f && t < 1.0f) {
                best_distance_sq = distance_sq;
                best_edge = static_cast<int>(i);
            }
        }

        return best_edge;
    }

    std::optional<glm::vec3> SelectionService::resolveInteractivePolygonWorldPoint(const glm::vec2 screen_point) const {
        const auto& session = interactive_selection_;
        if (!rendering_manager_ || !session.viewport_context || !session.viewport_context->viewport ||
            !session.viewport_context->info.valid()) {
            return std::nullopt;
        }
        const glm::ivec2 rendered_size = rendering_manager_->getRenderedSize();
        if (rendered_size.x <= 0 || rendered_size.y <= 0) {
            return std::nullopt;
        }
        const auto& context = *session.viewport_context;
        const auto render_point = screenToRender(screen_point, context.info);
        const glm::ivec2 sampled_pixel{
            static_cast<int>(render_point.x), static_cast<int>(render_point.y)};
        const auto depth = rendering_manager_->sampleDepthAt(
            sampled_pixel,
            {context.info.render_width, context.info.render_height},
            context.panel);
        if (depth.hit()) {
            const glm::vec3 world = context.frame_view.unprojectRasterPixel(
                glm::vec2(sampled_pixel), depth.view_depth);
            if (Viewport::isValidWorldPosition(world)) {
                return world;
            }
        }

        const glm::vec3 forward = rendering::cameraForward(context.frame_view.rotation);
        const glm::vec3 to_pivot =
            context.viewport->camera.pivot - context.frame_view.translation;
        float fallback_distance = 10.0f;
        if (context.frame_view.orthographic) {
            if (const float pivot_depth = glm::dot(to_pivot, forward);
                rendering::isValidViewDepth(pivot_depth, true)) {
                fallback_distance = pivot_depth;
            }
        } else if (const float pivot_distance = glm::length(to_pivot); pivot_distance > 0.1f) {
            fallback_distance = pivot_distance;
        }
        const glm::vec3 fallback_world = context.frame_view.unprojectRasterPixel(
            render_point, fallback_distance);
        return Viewport::isValidWorldPosition(fallback_world)
                   ? std::optional<glm::vec3>{fallback_world}
                   : std::nullopt;
    }

    std::optional<glm::vec3> SelectionService::resolveViewerWorldPoint(const RenderingManager& rendering_manager,
                                                                       const Viewport& viewport,
                                                                       const SplitViewPanelId panel,
                                                                       const ViewportInfo& info,
                                                                       const glm::vec2 screen_point) {
        const glm::ivec2 rendered_size = rendering_manager.getRenderedSize();
        if (!info.valid() || rendered_size.x <= 0 || rendered_size.y <= 0) {
            return std::nullopt;
        }

        const auto settings = rendering_manager.getSettings();
        Viewport projection_viewport = viewport;
        projection_viewport.windowSize = {info.render_width, info.render_height};
        const auto render_point = screenToRender(screen_point, info);
        // The sample carries its own validity: an orthographic hit at or behind the eye
        // plane has a zero or negative depth and is still a surface.
        const auto depth = rendering_manager.sampleDepthAt(
            {static_cast<int>(render_point.x), static_cast<int>(render_point.y)},
            {info.render_width, info.render_height},
            panel);
        const float ortho_scale = viewerRasterOrthoScale(projection_viewport, info, settings);

        if (depth.hit()) {
            const glm::vec3 world = projection_viewport.unprojectPixel(
                render_point.x,
                render_point.y,
                depth,
                settings.focal_length_mm,
                settings.orthographic,
                ortho_scale);
            if (Viewport::isValidWorldPosition(world)) {
                return world;
            }
        }

        // No surface under the pixel: the point lies at the pivot's depth. A parallel
        // projection measures that depth along the view axis, where it may be negative.
        const glm::vec3 forward = rendering::cameraForward(projection_viewport.camera.R);
        const glm::vec3 to_pivot = projection_viewport.camera.pivot - projection_viewport.camera.t;
        float fallback_distance = 10.0f;
        if (settings.orthographic) {
            if (const float pivot_depth = glm::dot(to_pivot, forward);
                rendering::isValidViewDepth(pivot_depth, true)) {
                fallback_distance = pivot_depth;
            }
        } else if (const float pivot_distance = glm::length(to_pivot); pivot_distance > 0.1f) {
            fallback_distance = pivot_distance;
        }
        const glm::vec3 fallback_world =
            projection_viewport.unprojectPixel(
                render_point.x,
                render_point.y,
                fallback_distance,
                settings.focal_length_mm,
                settings.orthographic,
                ortho_scale);
        if (Viewport::isValidWorldPosition(fallback_world)) {
            return fallback_world;
        }

        return projection_viewport.camera.t + forward * fallback_distance;
    }

    std::optional<glm::vec2> SelectionService::projectInteractivePolygonWorldPoint(const glm::vec3 world_point) const {
        const auto& session = interactive_selection_;
        if (!rendering_manager_ || !session.viewport_context || !session.viewport_context->viewport ||
            !session.viewport_context->info.valid()) {
            return std::nullopt;
        }

        const auto& info = session.viewport_context->info;
        const auto projected = projectWorldPointForFrame(
            session.viewport_context->frame_view, world_point);
        if (!projected) {
            return std::nullopt;
        }

        const float scale_x = info.width / static_cast<float>(std::max(info.render_width, 1));
        const float scale_y = info.height / static_cast<float>(std::max(info.render_height, 1));
        return glm::vec2(info.x + projected->x * scale_x,
                         info.y + projected->y * scale_y);
    }

    bool SelectionService::shouldClosePolygonPreview() const {
        const auto& session = interactive_selection_;
        if (!session.active || session.shape != SelectionShape::Polygon) {
            return false;
        }
        if (session.polygon_closed) {
            return true;
        }

        glm::vec2 close_anchor = session.points.front();
        if (!session.polygon_world_points.empty()) {
            if (const auto projected = projectInteractivePolygonWorldPoint(session.polygon_world_points.front())) {
                close_anchor = *projected;
            }
        }

        return session.points.size() >= 3 &&
               glm::distance(close_anchor, session.cursor_pos) < POLYGON_CLOSE_DISTANCE_PX;
    }

    bool SelectionService::applyFilters(core::Tensor& selection, const SelectionFilterState& filters,
                                        const std::vector<bool>& node_mask,
                                        const std::optional<SplitViewPanelId> panel) const {
        LOG_TIMER("SelectionService::applyFilters");
        if (!scene_manager_ || !rendering_manager_ || !selection.is_valid()) {
            return false;
        }

        if (filters.displayed_rows_only) {
            auto visible = rendering_manager_->selectionVisibility(*scene_manager_, filters.match_isolation);
            if (visible.is_valid() && visible.numel() == selection.numel()) {
                if (visible.device() != selection.device())
                    visible = visible.to(selection.device());
                selection.and_live_(visible.reshape(selection.shape()));
            }
        }

        if (nodeMaskRestrictsSelection(node_mask)) {
            LOG_TIMER("applyFilters.filter_selection_by_node_mask");
            const bool any_allowed = std::any_of(node_mask.begin(), node_mask.end(),
                                                 [](const bool enabled) { return enabled; });
            if (!any_allowed) {
                selection.zero_();
            } else if (const auto transform_indices = scene_manager_->getScene().getTransformIndices();
                       transform_indices && transform_indices->is_valid() &&
                       transform_indices->numel() == selection.numel() &&
                       rendering::filter_selection_by_node_mask(selection, *transform_indices, node_mask)) {
                // Filtered in place.
            } else {
                selection.zero_();
                LOG_WARN("SelectionService: node scope cannot be evaluated, transform indices are missing or mismatched");
                return false;
            }
        }

        if (filters.crop_filter) {
            applyCropFilter(selection, nullptr, nullptr, nullptr, nullptr, nullptr, true, panel);
        }
        return !filters.depth_filter || applyDepthFilter(selection, filters, panel);
    }

    std::optional<const core::Tensor*> SelectionService::ringEligibilityMask(
        const SelectionFilterState& filters,
        const std::vector<bool>& node_mask,
        const std::size_t expected_size,
        const std::optional<SplitViewPanelId> panel) const {
        if (!scene_manager_ || !rendering_manager_ || expected_size == 0) {
            return nullptr;
        }

        core::Tensor displayed_rows;
        if (filters.displayed_rows_only) {
            displayed_rows = rendering_manager_->selectionVisibility(
                *scene_manager_, filters.match_isolation);
        }
        const bool displayed_rows_active =
            displayed_rows.is_valid() && displayed_rows.numel() == expected_size;
        const bool node_scope_active = nodeMaskRestrictsSelection(node_mask);
        const bool crop_active = filters.crop_filter &&
                                 (scene_manager_->getActiveSelectionCropBoxId() != core::NULL_NODE ||
                                  scene_manager_->getActiveSelectionEllipsoidId() != core::NULL_NODE ||
                                  scene_manager_->getActiveSelectionCropPolygonId() != core::NULL_NODE);
        if (!displayed_rows_active && !node_scope_active && !crop_active) {
            ring_eligibility_cache_ = {};
            return nullptr;
        }

        SelectionFilterState non_depth_filters = filters;
        non_depth_filters.depth_filter = false;
        const auto settings = rendering_manager_->getSettings();
        const auto& scene = scene_manager_->getScene();
        const auto vis_rev = rendering_manager_->selectionVisibilityRevision();
        std::size_t filter_key = resolvedFilterKey(non_depth_filters, settings);
        hashCombine(filter_key, scene_manager_->selectionState().generation());
        hashCombine(filter_key, std::hash<std::uint64_t>{}(scene.selectionGeneration()));
        hashCombine(filter_key, std::hash<bool>{}(displayed_rows_active));
        hashCombine(filter_key, std::hash<bool>{}(vis_rev.isolation_enabled));
        hashCombine(filter_key, std::hash<int>{}(static_cast<int>(vis_rev.split_view_mode)));
        hashCombine(filter_key, std::hash<std::uint64_t>{}(vis_rev.isolation_revision));
        hashCombine(filter_key, std::hash<bool>{}(vis_rev.temporal_active));
        hashCombine(filter_key, std::hash<double>{}(vis_rev.temporal_seconds));
        hashCombine(filter_key, std::hash<std::uint64_t>{}(vis_rev.temporal_revision));
        hashCombine(filter_key, std::hash<bool>{}(panel.has_value()));
        if (panel) {
            hashCombine(filter_key, std::hash<int>{}(static_cast<int>(*panel)));
        }
        for (const bool enabled : node_mask) {
            hashCombine(filter_key, std::hash<bool>{}(enabled));
        }

        const std::uint64_t model_revision = scene.renderGeneration();
        const core::SplatData* const model = scene.peekCombinedModel();
        if (ring_eligibility_cache_.model_revision == model_revision &&
            ring_eligibility_cache_.filter_key == filter_key &&
            ring_eligibility_cache_.count == expected_size &&
            ring_eligibility_cache_.model == model &&
            ring_eligibility_cache_.mask.is_valid()) {
            return &ring_eligibility_cache_.mask;
        }

        auto eligibility = core::Tensor::ones(
            {expected_size}, core::Device::CUDA, core::DataType::Bool);
        if (!applyFilters(eligibility, non_depth_filters, node_mask, panel)) {
            ring_eligibility_cache_ = {};
            return std::nullopt;
        }
        eligibility.set_stream(core::getCurrentCUDAStream());
        ring_eligibility_cache_ = {
            .model_revision = model_revision,
            .filter_key = filter_key,
            .count = expected_size,
            .model = model,
            .mask = std::move(eligibility),
        };
        return &ring_eligibility_cache_.mask;
    }

    void SelectionService::applyCropFilter(core::Tensor& selection,
                                           const core::Tensor* crop_box_transform,
                                           const core::Tensor* crop_box_min,
                                           const core::Tensor* crop_box_max,
                                           const core::Tensor* ellipsoid_transform,
                                           const core::Tensor* ellipsoid_radii,
                                           const bool use_scene_filters,
                                           const std::optional<SplitViewPanelId> panel) const {
        LOG_TIMER("SelectionService::applyCropFilter");
        if (!scene_manager_ || !selection.is_valid()) {
            return;
        }

        auto render_lock = [&] {
            LOG_TIMER("applyCropFilter.acquireLiveModelRenderLock");
            return acquireLiveModelRenderLock(scene_manager_);
        }();
        auto render_state = rendering_manager_
                                ? rendering_manager_->buildSelectionRenderState(*scene_manager_, false, panel)
                                : scene_manager_->buildRenderState();
        if (!rendering_manager_)
            render_state.combined_model = scene_manager_->getModelForRendering();
        const auto* const model = render_state.combined_model;
        if (!model || model->size() == 0) {
            return;
        }

        const auto& means = model->means();
        if (!means.is_valid() || means.size(0) != selection.size(0)) {
            return;
        }

        core::Tensor crop_t;
        core::Tensor crop_min;
        core::Tensor crop_max;
        const core::Tensor* crop_t_ptr = nullptr;
        const core::Tensor* crop_min_ptr = nullptr;
        const core::Tensor* crop_max_ptr = nullptr;
        bool crop_inverse = false;

        if (crop_box_transform && crop_box_min && crop_box_max) {
            crop_t_ptr = crop_box_transform;
            crop_min_ptr = crop_box_min;
            crop_max_ptr = crop_box_max;
        } else if (use_scene_filters) {
            if (const auto* const cb =
                    findRenderableByNodeId(render_state.cropboxes, scene_manager_->getActiveSelectionCropBoxId());
                cb && cb->data) {
                const glm::mat4 inv_transform = glm::inverse(cb->world_transform);
                const float* const t_ptr = glm::value_ptr(inv_transform);
                crop_t = core::Tensor::from_vector(std::vector<float>(t_ptr, t_ptr + 16), {4, 4});
                crop_min = core::Tensor::from_vector({cb->data->min.x, cb->data->min.y, cb->data->min.z}, {3});
                crop_max = core::Tensor::from_vector({cb->data->max.x, cb->data->max.y, cb->data->max.z}, {3});
                crop_t_ptr = &crop_t;
                crop_min_ptr = &crop_min;
                crop_max_ptr = &crop_max;
                crop_inverse = cb->data->inverse;
            }
        }

        core::Tensor ellip_t;
        core::Tensor ellip_radii;
        const core::Tensor* ellip_t_ptr = nullptr;
        const core::Tensor* ellip_radii_ptr = nullptr;
        bool ellipsoid_inverse = false;

        if (ellipsoid_transform && ellipsoid_radii) {
            ellip_t_ptr = ellipsoid_transform;
            ellip_radii_ptr = ellipsoid_radii;
        } else if (use_scene_filters) {
            if (const auto* const el =
                    findRenderableByNodeId(render_state.ellipsoids, scene_manager_->getActiveSelectionEllipsoidId());
                el && el->data) {
                const glm::mat4 inv_transform = glm::inverse(el->world_transform);
                const float* const t_ptr = glm::value_ptr(inv_transform);
                ellip_t = core::Tensor::from_vector(std::vector<float>(t_ptr, t_ptr + 16), {4, 4});
                ellip_radii = core::Tensor::from_vector({el->data->radii.x, el->data->radii.y, el->data->radii.z}, {3});
                ellip_t_ptr = &ellip_t;
                ellip_radii_ptr = &ellip_radii;
                ellipsoid_inverse = el->data->inverse;
            }
        }

        // Polygons only come from the scene; the selection volumes are boxes and spheres.
        core::Tensor polygon_t;
        core::Tensor polygon_vertices;
        std::optional<rendering::SelectionCropPolygon> polygon;
        if (use_scene_filters) {
            if (const auto* const cp = findRenderableByNodeId(render_state.crop_polygons,
                                                              scene_manager_->getActiveSelectionCropPolygonId());
                cp && cp->data) {
                const glm::mat4 inv_transform = glm::inverse(cp->world_transform);
                const float* const t_ptr = glm::value_ptr(inv_transform);
                polygon_t = core::Tensor::from_vector(std::vector<float>(t_ptr, t_ptr + 16), {4, 4});
                std::vector<float> outline;
                outline.reserve(cp->data->vertices.size() * 2);
                for (const glm::vec2& vertex : cp->data->vertices)
                    outline.insert(outline.end(), {vertex.x, vertex.y});
                polygon_vertices = core::Tensor::from_vector(outline, {cp->data->vertices.size(), size_t{2}});
                polygon = rendering::SelectionCropPolygon{
                    .transform = &polygon_t,
                    .vertices = &polygon_vertices,
                    .half_depth = cp->data->half_depth,
                    .inverse = cp->data->inverse,
                };
            }
        }

        if (!crop_t_ptr && !ellip_t_ptr && !polygon) {
            return;
        }

        core::Tensor model_transforms_cuda;
        const core::Tensor* model_transforms_ptr = nullptr;
        if (!render_state.model_transforms.empty()) {
            LOG_TIMER("applyCropFilter.uploadModelTransformsToCuda");
            model_transforms_cuda = uploadModelTransformsToCuda(render_state.model_transforms);
            model_transforms_ptr = &model_transforms_cuda;
        }

        core::Tensor transform_indices_cuda;
        const core::Tensor* transform_indices_ptr = nullptr;
        if (render_state.transform_indices && render_state.transform_indices->is_valid() &&
            render_state.transform_indices->numel() == means.size(0)) {
            if (render_state.transform_indices->device() == core::Device::CUDA) {
                transform_indices_ptr = render_state.transform_indices.get();
            } else {
                LOG_TIMER("applyCropFilter.transform_indices_to_cuda");
                transform_indices_cuda = render_state.transform_indices->cuda();
                transform_indices_ptr = &transform_indices_cuda;
            }
        }

        {
            LOG_TIMER("applyCropFilter.filter_selection_by_crop");
            rendering::filter_selection_by_crop(
                selection, means,
                crop_t_ptr,
                crop_min_ptr,
                crop_max_ptr,
                crop_inverse,
                ellip_t_ptr,
                ellip_radii_ptr,
                ellipsoid_inverse,
                model_transforms_ptr,
                transform_indices_ptr,
                -1,
                polygon ? &*polygon : nullptr);
        }
    }

    bool SelectionService::applyDepthFilter(core::Tensor& selection, const SelectionFilterState& filters,
                                            const std::optional<SplitViewPanelId> panel) const {
        LOG_TIMER("SelectionService::applyDepthFilter");
        if (!scene_manager_ || !rendering_manager_ || !selection.is_valid()) {
            return false;
        }

        const auto settings = rendering_manager_->getSettings();
        if (!settings.depth_filter_enabled) {
            return true;
        }

        auto render_lock = [&] {
            LOG_TIMER("applyDepthFilter.acquireLiveModelRenderLock");
            return acquireLiveModelRenderLock(scene_manager_);
        }();
        auto render_state = rendering_manager_->buildSelectionRenderState(*scene_manager_, false, panel);
        const auto* const model = render_state.combined_model;
        if (!model || model->size() == 0) {
            LOG_WARN("SelectionService: depth filter has no model to evaluate");
            return false;
        }

        const auto& means = model->means();
        if (!means.is_valid() || means.size(0) != selection.size(0)) {
            LOG_WARN("SelectionService: depth filter cannot be evaluated, selection and model sizes differ");
            return false;
        }

        const glm::mat4 world_to_filter = depthFilterFrame(filters, settings).inv().toMat4();
        const float* const t_ptr = glm::value_ptr(world_to_filter);
        const auto depth_t = core::Tensor::from_vector(std::vector<float>(t_ptr, t_ptr + 16), {4, 4});
        const auto depth_min = core::Tensor::from_vector(
            {settings.depth_filter_min.x, settings.depth_filter_min.y, settings.depth_filter_min.z}, {3});
        const auto depth_max = core::Tensor::from_vector(
            {settings.depth_filter_max.x, settings.depth_filter_max.y, settings.depth_filter_max.z}, {3});

        core::Tensor model_transforms_cuda;
        const core::Tensor* model_transforms_ptr = nullptr;
        if (!render_state.model_transforms.empty()) {
            LOG_TIMER("applyDepthFilter.uploadModelTransformsToCuda");
            model_transforms_cuda = uploadModelTransformsToCuda(render_state.model_transforms);
            model_transforms_ptr = &model_transforms_cuda;
        }

        core::Tensor transform_indices_cuda;
        const core::Tensor* transform_indices_ptr = nullptr;
        if (render_state.transform_indices && render_state.transform_indices->is_valid() &&
            render_state.transform_indices->numel() == means.size(0)) {
            if (render_state.transform_indices->device() == core::Device::CUDA) {
                transform_indices_ptr = render_state.transform_indices.get();
            } else {
                LOG_TIMER("applyDepthFilter.transform_indices_to_cuda");
                transform_indices_cuda = render_state.transform_indices->cuda();
                transform_indices_ptr = &transform_indices_cuda;
            }
        }

        // Without per-row indices every row takes model transform 0. That is exact for one
        // transform and wrong for rows of any model placed differently.
        const auto& transforms = render_state.model_transforms;
        if (!transform_indices_ptr &&
            std::any_of(transforms.begin(), transforms.end(),
                        [&transforms](const glm::mat4& transform) { return transform != transforms.front(); })) {
            LOG_WARN("SelectionService: depth filter cannot be evaluated, model transform indices are missing");
            return false;
        }

        LOG_TIMER("applyDepthFilter.filter_selection_by_crop");
        return rendering::filter_selection_by_crop(
            selection, means,
            &depth_t, &depth_min, &depth_max, false,
            nullptr, nullptr, false,
            model_transforms_ptr,
            transform_indices_ptr);
    }

    void SelectionService::clearInteractivePreviewState() {
        passive_ring_preview_key_valid_ = false;
        if (rendering_manager_) {
            rendering_manager_->clearSelectionPreviews();
            rendering_manager_->markDirty(DirtyFlag::SELECTION, lfs::vis::FrameReason::Selection);
        }
    }

    const std::vector<bool>& SelectionService::effectiveNodeMask(const bool restrict_to_selected_nodes) const {
        if (!scene_manager_) {
            static const std::vector<bool> empty;
            return empty;
        }
        const auto& scene = scene_manager_->getScene();
        const auto render_generation = scene.renderGeneration();
        const auto selection_generation = scene_manager_->selectionState().generation();
        const auto* const model = scene.peekCombinedModel();
        if (effective_node_mask_cache_valid_ &&
            effective_node_mask_render_generation_ == render_generation &&
            effective_node_mask_selection_generation_ == selection_generation &&
            effective_node_mask_model_ == model &&
            effective_node_mask_restrict_to_selected_ == restrict_to_selected_nodes) {
            return effective_node_mask_cache_;
        }
        std::vector<bool> selected_node_mask;
        if (restrict_to_selected_nodes && scene_manager_->hasSelectedNode()) {
            const auto slots = scene.getCombinedSplatNodeSlots();
            selected_node_mask.assign(slots.size(), false);
            auto selected_ids = scene_manager_->getSelectedNodeIds();
            for (auto& selected_id : selected_ids) {
                const auto* selected = scene.getNodeById(selected_id);
                if (selected && selected->type == core::NodeType::CROPBOX &&
                    selected->parent_id != core::NULL_NODE) {
                    selected_id = selected->parent_id;
                }
            }
            for (const auto& slot : slots) {
                if (!slot.node) {
                    continue;
                }
                for (auto* node = slot.node; node;
                     node = node->parent_id == core::NULL_NODE ? nullptr : scene.getNodeById(node->parent_id)) {
                    if (std::find(selected_ids.begin(), selected_ids.end(), node->id) != selected_ids.end()) {
                        selected_node_mask[slot.slot_index] = true;
                        break;
                    }
                }
            }
        }
        effective_node_mask_cache_ = unlockedVisibleNodeMask(scene, selected_node_mask);
        effective_node_mask_render_generation_ = render_generation;
        effective_node_mask_selection_generation_ = selection_generation;
        effective_node_mask_model_ = model;
        effective_node_mask_restrict_to_selected_ = restrict_to_selected_nodes;
        effective_node_mask_cache_valid_ = true;
        return effective_node_mask_cache_;
    }

    std::vector<bool> SelectionService::effectiveNodeMaskForPanel(
        const bool restrict_to_selected_nodes,
        const std::optional<SplitViewPanelId> panel) const {
        auto mask = effectiveNodeMask(restrict_to_selected_nodes);
        if (!scene_manager_ || !rendering_manager_ || !panel) {
            return mask;
        }
        const auto panel_mask = rendering_manager_->panelSelectionNodeMask(*scene_manager_, panel);
        if (!panel_mask) {
            return mask;
        }
        if (mask.empty()) {
            return *panel_mask;
        }
        const std::size_t size = std::max(mask.size(), panel_mask->size());
        mask.resize(size, false);
        for (std::size_t i = 0; i < size; ++i) {
            mask[i] = mask[i] && i < panel_mask->size() && (*panel_mask)[i];
        }
        return mask;
    }

    void SelectionService::restrictToEffectiveNodeScope(core::Tensor& selection) const {
        if (!scene_manager_ || !selection.is_valid()) {
            return;
        }
        const auto node_mask = effectiveNodeMask(true);
        if (!nodeMaskRestrictsSelection(node_mask)) {
            return;
        }
        const auto transform_indices = scene_manager_->getScene().getTransformIndices();
        if (!transform_indices || !transform_indices->is_valid() ||
            transform_indices->numel() != selection.numel() ||
            !rendering::filter_selection_by_node_mask(selection, *transform_indices, node_mask)) {
            selection.zero_();
        }
    }

    SelectionFilterState SelectionService::defaultFilterState() const {
        SelectionFilterState filters{};
        if (!rendering_manager_) {
            return filters;
        }

        const auto settings = rendering_manager_->getSettings();
        filters.crop_filter = settings.crop_filter_for_selection;
        filters.depth_filter = settings.depth_filter_enabled;
        filters.restrict_to_selected_nodes = true;
        return filters;
    }

    SelectionFilterState SelectionService::commandFilterState(const int camera_index) const {
        auto filters = defaultFilterState();
        if (!filters.depth_filter) {
            return filters;
        }
        // A depth range is measured from the camera the command selects through: the
        // dataset camera, else the viewer panel. The frame stored in the render settings
        // only follows the viewer while the selection tool is active.
        filters.depth_filter_camera = datasetCameraFrame(scene_manager_, camera_index);
        if (!filters.depth_filter_camera) {
            if (const auto context = resolveCommandViewerContext(camera_index); context && context->valid()) {
                filters.depth_filter_camera =
                    lfs::geometry::EuclideanTransform(
                        glm::quat_cast(context->frame_view.rotation), context->frame_view.translation);
            }
        }
        return filters;
    }

} // namespace lfs::vis
