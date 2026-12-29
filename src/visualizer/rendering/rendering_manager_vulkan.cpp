/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/camera_views.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/undistort/undistort.hpp"
#include "core/error.hpp"
#include "core/event_bridge/localization_manager.hpp"
#include "core/image_loader.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/parameter_manager.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "diagnostics/vram_profiler.hpp"
#include "gt_comparison_cache_utils.hpp"
#include "io/pipelined_image_loader.hpp"
#include "io/video/video_color.hpp"
#include "model_renderability.hpp"
#include "point_cloud_vulkan_renderer.hpp"
#include "rendering/environment_image.hpp"
#include "rendering/environment_math.hpp"
#include "rendering/export_post_process.hpp"
#include "rendering/image_layout.hpp"
#include "rendering_manager.hpp"
#include "scene/scene_manager.hpp"
#include "scene_upscaler_registry.hpp"
#include "tools/unified_tool_registry.hpp"
#include "training/components/temporal_motion_state.hpp"
#include "training/trainer.hpp"
#include "training/training_manager.hpp"
#include "viewport_appearance_correction.hpp"
#include "viewport_interop_service.hpp"
#include "viewport_region_utils.hpp"
#include "viewport_request_builder.hpp"
#include "visualizer/scene_coordinate_utils.hpp"
#include "vksplat_viewport_renderer.hpp"
#include "vulkan_external_tensor.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace lfs::vis {

    namespace {
        [[nodiscard]] std::uint64_t inputLutHash(const std::shared_ptr<const lfs::io::video::CubeLut>& lut) {
            return lut ? lut->contentHash() : 0;
        }

        constexpr double kGpuLodRenderCapacityOverhead = 1.20;
        constexpr float kInteractiveResizeRenderScale = 0.33f;
        constexpr auto kTrainingOutputResizeStableDelay = std::chrono::milliseconds(120);

        [[nodiscard]] core::Tensor uploadTemporalMotion(const core::Scene& scene, const core::SplatData& model,
                                                        std::vector<std::tuple<core::Uuid, size_t, std::shared_ptr<const core::TemporalPlaybackTimeline>>>& ranges) {
            ranges.clear();
            const auto slots = scene.getCombinedSplatNodeSlots(&model);
            if (!std::ranges::any_of(slots, [](const auto& slot) {
                    return slot.node && slot.node->model && slot.node->model->has_temporal_motion();
                }))
                return {};

            constexpr auto word_count = lfs::training::temporal_motion_words;
            auto host = core::Tensor::empty({model.size(), word_count}, core::Device::CPU, core::DataType::Int32);
            auto* destination = host.ptr<std::int32_t>();
            size_t offset = 0;
            for (const auto& slot : slots) {
                const auto* source = slot.node ? slot.node->model.get() : nullptr;
                if (!source || source->size() > model.size() - offset)
                    return {};
                if (const auto& timeline = source->playback_timeline;
                    timeline && (!source->has_temporal_motion() ||
                                 !timeline->valid(source->size(), source->temporal_time_range->first_seconds,
                                                  source->temporal_time_range->last_seconds))) {
                    LOG_ERROR("Invalid temporal playback schedule for splat '{}'", slot.node->name);
                    return {};
                }
                ranges.emplace_back(slot.node->uuid, source->size(), source->playback_timeline);
                lfs::training::pack_temporal_motion_rows(*source, destination + offset * word_count);
                offset += source->size();
            }
            return offset == model.size() ? host.cuda() : core::Tensor{};
        }

        struct LodObjectFrame {
            glm::mat4 object_to_view{1.0f};
            float object_scale = 1.0f;
        };

        [[nodiscard]] LodObjectFrame makeLodObjectFrame(
            const lfs::rendering::FrameView& frame_view,
            const lfs::rendering::GaussianSceneState& scene) {
            glm::mat4 object_to_world(1.0f);
            if (scene.model_transforms && !scene.model_transforms->empty()) {
                object_to_world = scene.model_transforms->front();
            }

            const float sx = glm::length(glm::vec3(object_to_world[0]));
            const float sy = glm::length(glm::vec3(object_to_world[1]));
            const float sz = glm::length(glm::vec3(object_to_world[2]));
            const float object_scale = std::max({sx, sy, sz, 1.0f});

            return {.object_to_view = frame_view.getViewMatrix() * object_to_world,
                    .object_scale = object_scale};
        }

        [[nodiscard]] lfs::rendering::GaussianLodGpuTraversalState makeLodGpuTraversalState(
            const LodObjectFrame& lod_frame,
            const SparkLodController::LodParameters& params,
            const std::size_t node_count) {
            const glm::mat4 view_to_object = glm::inverse(lod_frame.object_to_view);
            glm::vec3 forward = -glm::vec3(view_to_object[2]);
            const float forward_length = glm::length(forward);
            if (forward_length > 1.0e-6f) {
                forward /= forward_length;
            } else {
                forward = {0.0f, 0.0f, -1.0f};
            }

            lfs::rendering::GaussianLodGpuTraversalState state;
            state.enabled = true;
            state.node_count = node_count;
            state.pixel_scale_limit = params.pixel_scale_limit;
            state.object_scale = params.object_scale;
            state.behind_camera_penalty = params.behind_camera_penalty;
            state.cone_foveation = params.cone_foveation;
            state.cone_inner_degrees = params.cone_inner_degrees;
            state.cone_outer_degrees = params.cone_outer_degrees;
            state.outside_view_foveation = params.outside_view_foveation;
            state.viewport_half_tan_x = params.viewport_half_tan_x;
            state.viewport_half_tan_y = params.viewport_half_tan_y;
            state.ortho_half_width = params.ortho_half_width;
            state.ortho_half_height = params.ortho_half_height;
            state.view_origin = glm::vec3(view_to_object[3]);
            state.view_forward = forward;
            state.object_to_view = lod_frame.object_to_view;
            state.viewport_foveation = params.viewport_foveation;
            state.orthographic = params.orthographic;
            return state;
        }

        struct LiveModelLockBundle {
            std::shared_lock<std::shared_mutex> lock;
            const lfs::core::Scene* scene = nullptr;
            LiveModelLockBundle() = default;
            LiveModelLockBundle(std::shared_lock<std::shared_mutex>&& l, const lfs::core::Scene* s)
                : lock(std::move(l)),
                  scene(s) {
                if (scene && lock.owns_lock()) {
                    scene->noteLiveModelLockAcquired();
                }
            }
            LiveModelLockBundle(LiveModelLockBundle&& other) noexcept
                : lock(std::move(other.lock)),
                  scene(other.scene) {
                other.scene = nullptr;
            }
            LiveModelLockBundle& operator=(LiveModelLockBundle&& other) noexcept {
                if (this != &other) {
                    if (scene && lock.owns_lock()) {
                        scene->noteLiveModelLockReleased();
                    }
                    lock = std::move(other.lock);
                    scene = other.scene;
                    other.scene = nullptr;
                }
                return *this;
            }
            ~LiveModelLockBundle() {
                if (scene && lock.owns_lock()) {
                    scene->noteLiveModelLockReleased();
                }
            }
            LiveModelLockBundle(const LiveModelLockBundle&) = delete;
            LiveModelLockBundle& operator=(const LiveModelLockBundle&) = delete;
            [[nodiscard]] bool owns_lock() const { return lock.owns_lock(); }
        };

        [[nodiscard]] std::optional<LiveModelLockBundle> acquireLiveModelRenderLock(
            const SceneManager* const scene_manager,
            const bool try_lock = false) {
            if (const auto* tm = scene_manager ? scene_manager->getTrainerManager() : nullptr) {
                if (const auto* trainer = tm->getTrainer()) {
                    const lfs::core::Scene* scene = trainer->getScene();
                    if (try_lock) {
                        std::shared_lock<std::shared_mutex> candidate(
                            trainer->getRenderMutex(), std::try_to_lock);
                        if (!candidate.owns_lock()) {
                            return std::nullopt;
                        }
                        return LiveModelLockBundle(std::move(candidate), scene);
                    }
                    return LiveModelLockBundle(
                        std::shared_lock<std::shared_mutex>(trainer->getRenderMutex()), scene);
                }
            }
            return std::nullopt;
        }

        [[nodiscard]] bool isRetryableSharedScratchUnavailable(const std::string_view error) {
            return error.find("shared scratch") != std::string_view::npos &&
                   (error.find("busy") != std::string_view::npos ||
                    error.find("capacity insufficient") != std::string_view::npos);
        }

        [[nodiscard]] DirtyMask vksplatOutputResizeRetryDirty(const DirtyMask frame_dirty) {
            return frame_dirty != 0 ? frame_dirty : DirtyFlag::VIEWPORT | DirtyFlag::CAMERA;
        }

        [[nodiscard]] DirtyMask vksplatSharedScratchRetryDirty(const DirtyMask frame_dirty) {
            return frame_dirty != 0 ? frame_dirty : DirtyFlag::SPLATS;
        }

        [[nodiscard]] std::pair<float, float> robustDepthDisplayRange(const float* src, std::size_t count) {
            std::vector<float> valid;
            valid.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                const float d = src[i];
                if (std::isfinite(d) && d > 0.0f && d < 1.0e9f) {
                    valid.push_back(d);
                }
            }
            if (valid.size() < 2) {
                return {0.0f, 0.0f};
            }

            constexpr float kLoQuantile = 0.02f;
            constexpr float kHiQuantile = 0.98f;
            const auto quantile = [&](float q) {
                const auto n = static_cast<std::size_t>(q * static_cast<float>(valid.size() - 1));
                std::nth_element(valid.begin(), valid.begin() + n, valid.end());
                return valid[n];
            };
            return {quantile(kLoQuantile), quantile(kHiQuantile)};
        }

        [[nodiscard]] glm::vec3 depthPaletteForDisplay(float near_t) {
            near_t = std::clamp(near_t, 0.0f, 1.0f);
            const glm::vec3 far_0(0.050f, 0.040f, 0.150f);
            const glm::vec3 far_1(0.060f, 0.195f, 0.500f);
            const glm::vec3 mid_0(0.000f, 0.500f, 0.650f);
            const glm::vec3 mid_1(0.360f, 0.735f, 0.410f);
            const glm::vec3 near_0(0.965f, 0.820f, 0.300f);
            const glm::vec3 near_1(0.985f, 0.430f, 0.125f);

            if (near_t < 0.20f) {
                return glm::mix(far_0, far_1, glm::smoothstep(0.00f, 0.20f, near_t));
            }
            if (near_t < 0.43f) {
                return glm::mix(far_1, mid_0, glm::smoothstep(0.20f, 0.43f, near_t));
            }
            if (near_t < 0.67f) {
                return glm::mix(mid_0, mid_1, glm::smoothstep(0.43f, 0.67f, near_t));
            }
            if (near_t < 0.86f) {
                return glm::mix(mid_1, near_0, glm::smoothstep(0.67f, 0.86f, near_t));
            }
            return glm::mix(near_0, near_1, glm::smoothstep(0.86f, 1.00f, near_t));
        }

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> makeDepthDisplayTensor(
            const lfs::core::Tensor& depth,
            const lfs::rendering::DepthVisualizationMode depth_visualization_mode,
            const glm::vec3& background_color) {
            if (!depth.is_valid() || depth.ndim() != 2) {
                return {};
            }

            auto depth_cpu = depth.cpu().contiguous();
            const int height = static_cast<int>(depth_cpu.size(0));
            const int width = static_cast<int>(depth_cpu.size(1));
            if (width <= 0 || height <= 0) {
                return {};
            }

            const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
            std::vector<float> output(3 * pixel_count, 0.0f);
            const float* const src = depth_cpu.ptr<float>();
            if (!src) {
                return {};
            }

            const auto [range_lo, range_hi] = robustDepthDisplayRange(src, pixel_count);
            const float range_span = range_hi - range_lo;

            const bool grayscale =
                depth_visualization_mode == lfs::rendering::DepthVisualizationMode::Grayscale;
            for (std::size_t idx = 0; idx < pixel_count; ++idx) {
                const float d = src[idx];
                glm::vec3 color = background_color;
                if (std::isfinite(d) && d > 0.0f && d < 1.0e9f && range_span > 1.0e-6f) {
                    const float depth_t = std::clamp((d - range_lo) / range_span, 0.0f, 1.0f);
                    const float near_t = 1.0f - depth_t;
                    color = grayscale ? glm::vec3(near_t) : depthPaletteForDisplay(near_t);
                }
                output[idx] = color.r;
                output[pixel_count + idx] = color.g;
                output[2 * pixel_count + idx] = color.b;
            }

            auto tensor = lfs::core::Tensor::from_vector(
                output,
                {std::size_t{3}, static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                lfs::core::Device::CPU);
            return std::make_shared<lfs::core::Tensor>(std::move(tensor));
        }

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> makeDepthDisplayTensor(
            const lfs::core::Tensor& depth,
            const RenderSettings& settings) {
            return makeDepthDisplayTensor(
                depth, settings.depth_visualization_mode, settings.background_color);
        }

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> makeNormalDisplayTensor(
            const lfs::core::Tensor& normal) {
            if (!normal.is_valid() || normal.ndim() != 3) {
                return {};
            }
            const auto layout = lfs::rendering::detectImageLayout(normal);
            if (layout == lfs::rendering::ImageLayout::Unknown ||
                lfs::rendering::imageChannels(normal, layout) < 3) {
                return {};
            }

            auto normal_cpu = normal.cpu().contiguous();
            if (layout == lfs::rendering::ImageLayout::HWC) {
                normal_cpu = normal_cpu.permute({2, 0, 1}).contiguous();
            }

            const int height = static_cast<int>(normal_cpu.size(1));
            const int width = static_cast<int>(normal_cpu.size(2));
            if (width <= 0 || height <= 0) {
                return {};
            }

            const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
            std::vector<float> output(3 * pixel_count, 0.5f);
            const float* const src = normal_cpu.ptr<float>();
            if (!src) {
                return {};
            }

            for (std::size_t idx = 0; idx < pixel_count; ++idx) {
                glm::vec3 n(src[idx], src[pixel_count + idx], src[2 * pixel_count + idx]);
                const float len = glm::length(n);
                if (std::isfinite(len) && len > 1.0e-6f) {
                    n /= len;
                    const glm::vec3 color = glm::clamp(n * 0.5f + glm::vec3(0.5f),
                                                       glm::vec3(0.0f),
                                                       glm::vec3(1.0f));
                    output[idx] = color.r;
                    output[pixel_count + idx] = color.g;
                    output[2 * pixel_count + idx] = color.b;
                }
            }

            auto tensor = lfs::core::Tensor::from_vector(
                output,
                {std::size_t{3}, static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                lfs::core::Device::CPU);
            return std::make_shared<lfs::core::Tensor>(std::move(tensor));
        }

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> makeNormalDisplayFromDepthTensor(
            const lfs::core::Tensor& depth,
            const lfs::rendering::CameraIntrinsics& intrinsics) {
            if (!depth.is_valid() || depth.ndim() != 2 ||
                intrinsics.focal_x <= 0.0f || intrinsics.focal_y <= 0.0f) {
                return {};
            }

            auto depth_cpu = depth.cpu().contiguous();
            const int height = static_cast<int>(depth_cpu.size(0));
            const int width = static_cast<int>(depth_cpu.size(1));
            if (width <= 2 || height <= 2) {
                return {};
            }

            constexpr float kMinExpectedDepth = 1.0e-6f;
            constexpr float kMaxRelativeDepthJump = 0.05f;
            constexpr float kMinCrossNormSq = 1.0e-24f;
            const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
            std::vector<float> output(3 * pixel_count, 0.5f);
            const float* const src = depth_cpu.ptr<float>();
            if (!src) {
                return {};
            }

            const auto valid_depth = [](const float d) {
                return std::isfinite(d) && d >= kMinExpectedDepth && d < 1.0e9f;
            };
            const auto ray = [&](const int x, const int y) {
                return glm::vec3(
                    (static_cast<float>(x) + 0.5f - intrinsics.center_x) / intrinsics.focal_x,
                    (static_cast<float>(y) + 0.5f - intrinsics.center_y) / intrinsics.focal_y,
                    1.0f);
            };

            for (int y = 1; y < height - 1; ++y) {
                for (int x = 1; x < width - 1; ++x) {
                    const std::size_t idx = static_cast<std::size_t>(y) * width + x;
                    const float center = src[idx];
                    if (!valid_depth(center)) {
                        continue;
                    }

                    const float dxp = src[idx + 1];
                    const float dxm = src[idx - 1];
                    const float dyp = src[idx + width];
                    const float dym = src[idx - width];
                    const float jump_limit = kMaxRelativeDepthJump * center;
                    if (!valid_depth(dxp) || !valid_depth(dxm) ||
                        !valid_depth(dyp) || !valid_depth(dym) ||
                        std::abs(dxp - center) > jump_limit ||
                        std::abs(dxm - center) > jump_limit ||
                        std::abs(dyp - center) > jump_limit ||
                        std::abs(dym - center) > jump_limit) {
                        continue;
                    }

                    const glm::vec3 tx = dxp * ray(x + 1, y) - dxm * ray(x - 1, y);
                    const glm::vec3 ty = dyp * ray(x, y + 1) - dym * ray(x, y - 1);
                    glm::vec3 n = glm::cross(tx, ty);
                    const float norm_sq = glm::dot(n, n);
                    if (!std::isfinite(norm_sq) || norm_sq < kMinCrossNormSq) {
                        continue;
                    }

                    if (glm::dot(n, ray(x, y)) > 0.0f) {
                        n = -n;
                    }
                    n = glm::normalize(n);
                    const glm::vec3 color = glm::clamp(n * 0.5f + glm::vec3(0.5f),
                                                       glm::vec3(0.0f),
                                                       glm::vec3(1.0f));
                    output[idx] = color.r;
                    output[pixel_count + idx] = color.g;
                    output[2 * pixel_count + idx] = color.b;
                }
            }

            auto tensor = lfs::core::Tensor::from_vector(
                output,
                {std::size_t{3}, static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                lfs::core::Device::CPU);
            return std::make_shared<lfs::core::Tensor>(std::move(tensor));
        }

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> resizeChwDisplayTensor(
            const std::shared_ptr<lfs::core::Tensor>& image,
            const glm::ivec2 target_size) {
            if (!image || !image->is_valid() || image->ndim() != 3 ||
                target_size.x <= 0 || target_size.y <= 0) {
                return {};
            }
            const auto layout = lfs::rendering::detectImageLayout(*image);
            if (layout == lfs::rendering::ImageLayout::Unknown) {
                return {};
            }

            lfs::core::Tensor src = *image;
            if (src.dtype() == lfs::core::DataType::UInt8) {
                src = src.to(lfs::core::DataType::Float32) / 255.0f;
            } else if (src.dtype() != lfs::core::DataType::Float32) {
                src = src.to(lfs::core::DataType::Float32);
            }
            if (layout == lfs::rendering::ImageLayout::HWC) {
                src = src.permute({2, 0, 1}).contiguous();
            }
            src = src.cpu().contiguous();

            const int src_channels = static_cast<int>(src.size(0));
            const int src_height = static_cast<int>(src.size(1));
            const int src_width = static_cast<int>(src.size(2));
            if (src_channels <= 0 || src_width <= 0 || src_height <= 0) {
                return {};
            }
            if (src_width == target_size.x && src_height == target_size.y &&
                src_channels >= 3) {
                return std::make_shared<lfs::core::Tensor>(std::move(src));
            }

            const int dst_width = target_size.x;
            const int dst_height = target_size.y;
            const std::size_t dst_pixel_count =
                static_cast<std::size_t>(dst_width) * static_cast<std::size_t>(dst_height);
            std::vector<float> output(3 * dst_pixel_count, 0.0f);
            const float* const src_data = src.ptr<float>();
            if (!src_data) {
                return {};
            }

            const auto sample = [&](const int channel, const int x, const int y) {
                const int c = std::clamp(channel, 0, src_channels - 1);
                return src_data[(static_cast<std::size_t>(c) * src_height + y) * src_width + x];
            };

            const float scale_x = static_cast<float>(src_width) / static_cast<float>(dst_width);
            const float scale_y = static_cast<float>(src_height) / static_cast<float>(dst_height);
            for (int y = 0; y < dst_height; ++y) {
                float src_y = (static_cast<float>(y) + 0.5f) * scale_y - 0.5f;
                int y0 = static_cast<int>(std::floor(src_y));
                float wy = src_y - static_cast<float>(y0);
                if (y0 < 0) {
                    y0 = 0;
                    wy = 0.0f;
                }
                int y1 = y0 + 1;
                if (y1 >= src_height) {
                    y1 = y0 = src_height - 1;
                    wy = 0.0f;
                }

                for (int x = 0; x < dst_width; ++x) {
                    float src_x = (static_cast<float>(x) + 0.5f) * scale_x - 0.5f;
                    int x0 = static_cast<int>(std::floor(src_x));
                    float wx = src_x - static_cast<float>(x0);
                    if (x0 < 0) {
                        x0 = 0;
                        wx = 0.0f;
                    }
                    int x1 = x0 + 1;
                    if (x1 >= src_width) {
                        x1 = x0 = src_width - 1;
                        wx = 0.0f;
                    }

                    const std::size_t dst_idx = static_cast<std::size_t>(y) * dst_width + x;
                    for (int c = 0; c < 3; ++c) {
                        const float top =
                            glm::mix(sample(c, x0, y0), sample(c, x1, y0), wx);
                        const float bottom =
                            glm::mix(sample(c, x0, y1), sample(c, x1, y1), wx);
                        output[static_cast<std::size_t>(c) * dst_pixel_count + dst_idx] =
                            glm::mix(top, bottom, wy);
                    }
                }
            }

            auto tensor = lfs::core::Tensor::from_vector(
                output,
                {std::size_t{3},
                 static_cast<std::size_t>(dst_height),
                 static_cast<std::size_t>(dst_width)},
                lfs::core::Device::CPU);
            return std::make_shared<lfs::core::Tensor>(std::move(tensor));
        }

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> makeGTComparePlaceholderTensor(
            glm::ivec2 size,
            const glm::vec3 tint) {
            size.x = std::max(size.x, 1);
            size.y = std::max(size.y, 1);
            const std::size_t pixel_count =
                static_cast<std::size_t>(size.x) * static_cast<std::size_t>(size.y);
            std::vector<float> output(3 * pixel_count, 0.0f);
            for (int y = 0; y < size.y; ++y) {
                for (int x = 0; x < size.x; ++x) {
                    const bool stripe = ((x / 18) + (y / 18)) % 2 == 0;
                    const glm::vec3 color = glm::clamp(
                        tint + glm::vec3(stripe ? 0.045f : 0.0f),
                        glm::vec3(0.0f),
                        glm::vec3(1.0f));
                    const std::size_t idx = static_cast<std::size_t>(y) * size.x + x;
                    output[idx] = color.r;
                    output[pixel_count + idx] = color.g;
                    output[2 * pixel_count + idx] = color.b;
                }
            }

            auto tensor = lfs::core::Tensor::from_vector(
                output,
                {std::size_t{3}, static_cast<std::size_t>(size.y), static_cast<std::size_t>(size.x)},
                lfs::core::Device::CPU);
            return std::make_shared<lfs::core::Tensor>(std::move(tensor));
        }

        [[nodiscard]] std::vector<ViewportInteractionPanel> buildVulkanInteractionPanels(
            const Viewport& primary_viewport,
            const SplitViewService& split_view_service,
            const RenderSettings& settings,
            const bool wipe,
            const glm::vec2& screen_viewport_pos,
            const glm::vec2& screen_viewport_size) {
            std::vector<ViewportInteractionPanel> panels;
            if (screen_viewport_size.x <= 0.0f || screen_viewport_size.y <= 0.0f) {
                return panels;
            }

            const int full_screen_width = std::max(static_cast<int>(std::lround(screen_viewport_size.x)), 1);
            const int full_screen_height = std::max(static_cast<int>(std::lround(screen_viewport_size.y)), 1);
            const auto make_panel = [&](const SplitViewPanelId panel_id,
                                        const Viewport* const viewport,
                                        const float offset_x,
                                        const float width) {
                panels.push_back({
                    .panel = panel_id,
                    .viewport_data =
                        {.rotation = viewport->getRotationMatrix(),
                         .translation = viewport->getTranslation(),
                         .size = {
                             std::max(static_cast<int>(std::lround(width)), 1),
                             full_screen_height,
                         },
                         .focal_length_mm = settings.focal_length_mm,
                         .orthographic = settings.orthographic,
                         .ortho_scale = viewport->effectiveOrthoScale(settings.ortho_scale)},
                    .viewport_pos = {screen_viewport_pos.x + offset_x, screen_viewport_pos.y},
                    .viewport_size = {width, screen_viewport_size.y},
                });
            };

            const auto layouts = split_view_service.panelLayouts(settings, full_screen_width);
            if (wipe || !layouts || full_screen_width <= 1) {
                make_panel(SplitViewPanelId::Left, &primary_viewport, 0.0f, screen_viewport_size.x);
                return panels;
            }

            panels.reserve(layouts->size());
            make_panel(SplitViewPanelId::Left,
                       &primary_viewport,
                       static_cast<float>((*layouts)[0].x),
                       static_cast<float>((*layouts)[0].width));
            make_panel(SplitViewPanelId::Right,
                       &split_view_service.secondaryViewport(),
                       static_cast<float>((*layouts)[1].x),
                       static_cast<float>((*layouts)[1].width));
            return panels;
        }

        // CPU split-view composite kept ONLY for capture/screenshot — runs lazily on
        // demand when captureViewportImage() is called, never per-frame. Mirrors the
        // pixel-for-pixel result of the Vulkan split_view.frag shader so screenshots
        // match what the user sees on screen.
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> composeSplitViewCpuImpl(
            const VulkanSplitViewParams& params,
            const glm::ivec2& output_size) {
            const auto load_panel = [](const std::shared_ptr<const lfs::core::Tensor>& image)
                -> std::optional<std::tuple<lfs::core::Tensor, int, int, int>> {
                if (!image || !image->is_valid() || image->ndim() != 3) {
                    return std::nullopt;
                }
                const auto layout = lfs::rendering::detectImageLayout(*image);
                if (layout == lfs::rendering::ImageLayout::Unknown) {
                    return std::nullopt;
                }
                lfs::core::Tensor t = *image;
                if (t.dtype() == lfs::core::DataType::UInt8) {
                    t = t.to(lfs::core::DataType::Float32) / 255.0f;
                } else if (t.dtype() != lfs::core::DataType::Float32) {
                    t = t.to(lfs::core::DataType::Float32);
                }
                if (layout == lfs::rendering::ImageLayout::HWC) {
                    t = t.permute({2, 0, 1}).contiguous();
                }
                t = t.cpu().contiguous();
                const int w = static_cast<int>(layout == lfs::rendering::ImageLayout::HWC
                                                   ? image->size(1)
                                                   : image->size(2));
                const int h = static_cast<int>(layout == lfs::rendering::ImageLayout::HWC
                                                   ? image->size(0)
                                                   : image->size(1));
                const int c = static_cast<int>(layout == lfs::rendering::ImageLayout::HWC
                                                   ? image->size(2)
                                                   : image->size(0));
                return std::make_tuple(std::move(t), w, h, c);
            };
            auto left_data = load_panel(params.left.image);
            auto right_data = load_panel(params.right.image);
            if (!left_data || !right_data) {
                return {};
            }

            // CPU readback tensors are tight (exactly valid-size). Panel
            // uv_scale/uv_clamp_max were authored for padded GPU pool textures
            // and would crop/zoom any panel whose size is not a 64-px bucket.
            VulkanSplitViewPanel left_panel = params.left;
            VulkanSplitViewPanel right_panel = params.right;
            const auto apply_tight_cpu_uv = [](VulkanSplitViewPanel& panel, const int w, const int h) {
                const int tex_w = std::max(w, 1);
                const int tex_h = std::max(h, 1);
                panel.uv_scale = {1.0f, 1.0f};
                panel.uv_clamp_max = {
                    (static_cast<float>(tex_w) - 0.5f) / static_cast<float>(tex_w),
                    (static_cast<float>(tex_h) - 0.5f) / static_cast<float>(tex_h),
                };
            };
            apply_tight_cpu_uv(left_panel, std::get<1>(*left_data), std::get<2>(*left_data));
            apply_tight_cpu_uv(right_panel, std::get<1>(*right_data), std::get<2>(*right_data));

            const auto load_environment = [&params](const VulkanEnvironmentParams& environment) {
                std::shared_ptr<const lfs::rendering::EnvironmentImage> image;
                if (!params.loss_visualization && environment.enabled && !environment.skybox_sh &&
                    environment.map_path && !environment.map_path->empty()) {
                    auto loaded = lfs::rendering::loadEnvironmentImageShared(*environment.map_path);
                    if (loaded) {
                        image = *loaded;
                    }
                }
                return image;
            };
            const auto left_environment = load_environment(params.left.environment);
            const auto right_environment = load_environment(params.right.environment);

            const int width = output_size.x;
            const int height = output_size.y;
            if (width <= 0 || height <= 0) {
                return {};
            }
            const std::size_t pixel_count = static_cast<std::size_t>(width) * height;
            std::vector<float> output(3 * pixel_count, 0.0f);
            for (std::size_t i = 0; i < pixel_count; ++i) {
                output[i] = params.background.r;
                output[pixel_count + i] = params.background.g;
                output[2 * pixel_count + i] = params.background.b;
            }

            const auto sample = [&params](const lfs::core::Tensor& tensor, const int w, const int h,
                                          const float u, const float v, const int channel) {
                // Match texture(...): normalized coordinates address texel centers and use the
                // Vulkan sampler's linear filtering, with edge samples clamped to the texture.
                const float sample_x = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(w) - 0.5f;
                const float sample_y = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(h) - 0.5f;
                const int x0_unclamped = static_cast<int>(std::floor(sample_x));
                const int y0_unclamped = static_cast<int>(std::floor(sample_y));
                const int x0 = std::clamp(x0_unclamped, 0, w - 1);
                const int y0 = std::clamp(y0_unclamped, 0, h - 1);
                const int x1 = std::clamp(x0_unclamped + 1, 0, w - 1);
                const int y1 = std::clamp(y0_unclamped + 1, 0, h - 1);
                const float tx = sample_x - static_cast<float>(x0_unclamped);
                const float ty = sample_y - static_cast<float>(y0_unclamped);
                const float* data = tensor.ptr<float>();
                const auto at = [data, w, h, channel, &params](const int x, const int y) {
                    const float value = data[(static_cast<std::size_t>(channel) * h + y) * w + x];
                    // Uploads round each texel to RGBA8 before the sampler interpolates it.
                    return params.loss_visualization
                               ? std::floor(std::clamp(value, 0.0f, 1.0f) * 255.0f + 0.5f) / 255.0f
                               : value;
                };
                return std::lerp(std::lerp(at(x0, y0), at(x1, y0), tx),
                                 std::lerp(at(x0, y1), at(x1, y1), tx), ty);
            };

            const int rect_x = params.content_rect.x;
            const int rect_y = params.content_rect.y;
            const int rect_w = std::max(params.content_rect.z, 1);
            const int rect_h = std::max(params.content_rect.w, 1);
            const int divider = rect_x + splitViewDividerPixel(rect_w, params.split_position);
            const float split_x = static_cast<float>(rect_x) +
                                  std::clamp(params.split_position, 0.0f, 1.0f) *
                                      static_cast<float>(rect_w);
            const float center_y = static_cast<float>(rect_y) + static_cast<float>(rect_h) * 0.5f;

            constexpr glm::vec3 kDividerColor(0.29f, 0.33f, 0.42f);
            constexpr float kMinBarWidthPx = 4.0f;
            constexpr float kHandleHeightPx = 80.0f;
            constexpr float kHandleWidthPx = 24.0f;
            constexpr float kCornerRadiusPx = 6.0f;
            constexpr float kGripSpacingPx = 10.0f;
            constexpr float kGripWidthPx = 2.0f;
            constexpr float kGripLengthPx = 12.0f;
            constexpr int kGripLineCount = 2;

            const auto write = [&](std::size_t idx, const glm::vec3& c) {
                output[idx] = c.r;
                output[pixel_count + idx] = c.g;
                output[2 * pixel_count + idx] = c.b;
            };

            const auto sample_panel_color = [&](const VulkanSplitViewPanel& panel,
                                                const auto& data,
                                                const auto& environment_image,
                                                const float u, const float v) {
                float panel_u = u;
                if (panel.normalize_x_to_panel) {
                    const float span = std::max(panel.end_position - panel.start_position, 1e-6f);
                    panel_u = (u - panel.start_position) / span;
                }
                const float panel_v = panel.flip_y ? 1.0f - v : v;
                const glm::vec2 clamp_max = glm::clamp(panel.uv_clamp_max,
                                                       glm::vec2(0.0f), glm::vec2(1.0f));
                const glm::vec2 texture_uv = glm::min(
                    (glm::vec2(panel_u, panel_v) * panel.texcoord_scale + panel.texcoord_offset) *
                        panel.uv_scale,
                    clamp_max);
                const auto sample_color = [&](const glm::vec2 sample_uv) {
                    return glm::vec3{
                        sample(std::get<0>(data), std::get<1>(data), std::get<2>(data),
                               sample_uv.x, sample_uv.y, 0),
                        sample(std::get<0>(data), std::get<1>(data), std::get<2>(data),
                               sample_uv.x, sample_uv.y, 1),
                        sample(std::get<0>(data), std::get<1>(data), std::get<2>(data),
                               sample_uv.x, sample_uv.y, 2)};
                };
                glm::vec3 color = sample_color(texture_uv);
                if (panel.spatial_filter) {
                    constexpr float kSpatialSharpenStrength = 0.18f;
                    const float texel_x = 1.0f / static_cast<float>(std::max(std::get<1>(data), 1));
                    const float texel_y = 1.0f / static_cast<float>(std::max(std::get<2>(data), 1));
                    const auto clamp_uv = [&clamp_max](const glm::vec2 uv) {
                        return glm::clamp(uv, glm::vec2(0.0f), clamp_max);
                    };
                    const glm::vec3 left = sample_color(clamp_uv(texture_uv - glm::vec2(texel_x, 0.0f)));
                    const glm::vec3 right = sample_color(clamp_uv(texture_uv + glm::vec2(texel_x, 0.0f)));
                    const glm::vec3 up = sample_color(clamp_uv(texture_uv - glm::vec2(0.0f, texel_y)));
                    const glm::vec3 down = sample_color(clamp_uv(texture_uv + glm::vec2(0.0f, texel_y)));
                    const glm::vec3 sharpened = color * (1.0f + 4.0f * kSpatialSharpenStrength) -
                                                (left + right + up + down) * kSpatialSharpenStrength;
                    color = glm::clamp(sharpened,
                                       glm::min(color, glm::min(glm::min(left, right), glm::min(up, down))),
                                       glm::max(color, glm::max(glm::max(left, right), glm::max(up, down))));
                }
                if (panel.environment.enabled && !params.loss_visualization) {
                    const auto& environment = panel.environment;
                    const auto& image = environment_image;
                    glm::vec3 background{0.0f};
                    if (environment.skybox_sh || image) {
                        namespace math = lfs::rendering::envmath;
                        auto direction = math::environmentWorldDirection(
                            panel_u * environment.viewport_size.x - 0.5f,
                            v * environment.viewport_size.y - 0.5f,
                            environment.viewport_size.x, environment.viewport_size.y,
                            environment.equirectangular_view,
                            environment.intrinsics.x, environment.intrinsics.y,
                            environment.intrinsics.z, environment.intrinsics.w,
                            &environment.camera_to_world[0][0],
                            environment.orthographic);
                        direction = math::rotateAroundY(direction, environment.rotation_radians);
                        if (environment.skybox_sh) {
                            const glm::vec3 data_dir = glm::normalize(
                                environment.skybox_world_to_data *
                                glm::vec3(direction.x, direction.y, direction.z));
                            const auto rgb = lfs::core::eval_skybox_sh_rgb(
                                *environment.skybox_sh, data_dir.x, data_dir.y, data_dir.z);
                            const float exposure_scale = std::exp2(environment.exposure);
                            background = glm::max(
                                glm::vec3(rgb[0], rgb[1], rgb[2]) * exposure_scale,
                                glm::vec3(0.0f));
                        } else {
                            const auto uv = math::equirectUvForDirection(direction);
                            const auto radiance = math::sampleEnvironmentBilinear(
                                [&](const int sx, const int sy) {
                                    const auto offset = (static_cast<std::size_t>(sy) * image->width + sx) * 3;
                                    return math::Vec3{image->pixels[offset], image->pixels[offset + 1], image->pixels[offset + 2]};
                                },
                                uv.u, uv.v, image->width, image->height);
                            const auto shaded = math::shadeEnvironmentSample(radiance, std::exp2(environment.exposure),
                                                                             image->display_referred);
                            background = {shaded.x, shaded.y, shaded.z};
                        }
                    }
                    const float alpha = std::get<3>(data) >= 4
                                            ? std::clamp(sample(std::get<0>(data), std::get<1>(data), std::get<2>(data),
                                                                texture_uv.x, texture_uv.y, 3),
                                                         0.0f, 1.0f)
                                            : 1.0f;
                    color = color * alpha + background * (1.0f - alpha);
                }
                return color;
            };

            for (int y = rect_y; y < rect_y + rect_h; ++y) {
                const float v = splitViewPixelCenterUv(y, rect_y, rect_h);
                for (int x = rect_x; x < rect_x + rect_w; ++x) {
                    const float u = splitViewPixelCenterUv(x, rect_x, rect_w);
                    const std::size_t idx = static_cast<std::size_t>(y) * width + x;
                    glm::vec3 color;
                    if (params.loss_visualization) {
                        color = gtLossHeatmapColor(
                            sample_panel_color(left_panel, *left_data, left_environment, u, v),
                            sample_panel_color(right_panel, *right_data, right_environment, u, v));
                    } else if (x < divider) {
                        color = sample_panel_color(left_panel, *left_data, left_environment, u, v);
                    } else {
                        color = sample_panel_color(right_panel, *right_data, right_environment, u, v);
                    }
                    write(idx, color);

                    const float dist_from_split = std::abs(static_cast<float>(x) + 0.5f - split_x);
                    if (!params.loss_visualization && dist_from_split < kMinBarWidthPx * 0.5f) {
                        glm::vec3 divider_color = kDividerColor;
                        const float dist_from_center =
                            std::abs(static_cast<float>(y) + 0.5f - center_y);
                        const float handle_h = std::min(kHandleHeightPx, static_cast<float>(rect_h));
                        const float handle_w = std::min(kHandleWidthPx, static_cast<float>(rect_w));
                        if (dist_from_center < handle_h * 0.5f &&
                            dist_from_split < handle_w * 0.5f) {
                            const float corner_radius =
                                std::min(kCornerRadiusPx, std::min(handle_w, handle_h) * 0.5f);
                            const glm::vec2 corner_dist =
                                glm::vec2(dist_from_split, dist_from_center) -
                                (glm::vec2(handle_w, handle_h) * 0.5f - glm::vec2(corner_radius));
                            if (corner_dist.x <= 0.0f || corner_dist.y <= 0.0f ||
                                glm::length(corner_dist) <= corner_radius) {
                                divider_color = kDividerColor * 0.8f;
                                const float local_y = static_cast<float>(y) + 0.5f - center_y;
                                for (int i = -kGripLineCount; i <= kGripLineCount; ++i) {
                                    const float line_y = static_cast<float>(i) * kGripSpacingPx;
                                    if (std::abs(local_y - line_y) < kGripWidthPx &&
                                        dist_from_split < kGripLengthPx * 0.5f) {
                                        divider_color = glm::vec3(0.9f);
                                        break;
                                    }
                                }
                            }
                        }
                        write(idx, divider_color);
                    }
                }
            }

            auto tensor = lfs::core::Tensor::from_vector(
                output,
                {static_cast<std::size_t>(3),
                 static_cast<std::size_t>(height),
                 static_cast<std::size_t>(width)},
                lfs::core::Device::CPU);
            // The composite is already in screen order. HWC is the upright
            // capture contract; CHW readbacks are flipped by Python consumers.
            return std::make_shared<lfs::core::Tensor>(tensor.permute({1, 2, 0}).contiguous());
        }

        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> makeViewportCaptureImageHwc(
            lfs::core::Tensor image) {
            if (!image.is_valid() || image.ndim() != 3) {
                return std::make_shared<lfs::core::Tensor>(std::move(image));
            }

            const auto layout = lfs::rendering::detectImageLayout(image);
            if (layout == lfs::rendering::ImageLayout::CHW) {
                image = image.permute({1, 2, 0});
            }
            return std::make_shared<lfs::core::Tensor>(image.cpu().contiguous());
        }

        [[nodiscard]] lfs::rendering::FrameMetadata makeSplitMetadata(
            const lfs::rendering::FrameMetadata& left,
            const lfs::rendering::FrameMetadata& right,
            const float split_position) {
            const auto panel_metadata = [](const lfs::rendering::FrameMetadata& source,
                                           const float start,
                                           const float end) {
                lfs::rendering::FramePanelMetadata panel;
                if (source.depth_panel_count > 0) {
                    panel = source.depth_panels[0];
                }
                panel.start_position = start;
                panel.end_position = end;
                panel.near_plane = source.depth_panel_count > 0 ? panel.near_plane : source.near_plane;
                panel.far_plane = source.depth_panel_count > 0 ? panel.far_plane : source.far_plane;
                panel.orthographic = source.depth_panel_count > 0 ? panel.orthographic : source.orthographic;
                panel.depth_is_ndc = source.depth_panel_count > 0 ? panel.depth_is_ndc : source.depth_is_ndc;
                return panel;
            };
            lfs::rendering::FrameMetadata metadata{
                .depth_panels =
                    {panel_metadata(left, 0.0f, split_position),
                     panel_metadata(right, split_position, 1.0f)},
                .depth_panel_count = 2,
                .valid = true,
                .depth_is_ndc = left.valid ? left.depth_is_ndc : right.depth_is_ndc,
                .near_plane = left.valid ? left.near_plane : right.near_plane,
                .far_plane = left.valid ? left.far_plane : right.far_plane,
                .orthographic = left.valid ? left.orthographic : right.orthographic};
            return metadata;
        }

        [[nodiscard]] glm::mat3 skyboxWorldToData(const SceneRenderState& scene_state) {
            return scene_state.skybox_world_to_data;
        }

        [[nodiscard]] VulkanEnvironmentParams makeEnvironmentParams(
            const lfs::rendering::FrameView& frame_view, const RenderSettings& settings,
            const std::shared_ptr<const std::filesystem::path>& environment_map_path,
            const std::shared_ptr<const lfs::core::SkyboxSHSnapshot>& learned_skybox,
            const glm::mat3& skybox_world_to_data) {
            VulkanEnvironmentParams environment;
            const bool has_skybox = learned_skybox != nullptr;
            const bool use_skybox =
                settings.environment_mode == EnvironmentBackgroundMode::Skysphere && has_skybox;
            environment.enabled = environmentBackgroundEnabled(settings, has_skybox);
            environment.map_path = use_skybox ? nullptr : environment_map_path;
            environment.skybox_sh = use_skybox ? learned_skybox : nullptr;
            environment.skybox_world_to_data = skybox_world_to_data;
            environment.camera_to_world = frame_view.rotation;
            environment.viewport_size =
                glm::vec2(static_cast<float>(frame_view.size.x), static_cast<float>(frame_view.size.y));
            if (frame_view.intrinsics_override.has_value() && !frame_view.orthographic) {
                const auto& intr = *frame_view.intrinsics_override;
                environment.intrinsics =
                    glm::vec4(intr.focal_x, intr.focal_y, intr.center_x, intr.center_y);
            } else {
                const auto [fx, fy] =
                    lfs::rendering::computePixelFocalLengths(frame_view.size, frame_view.focal_length_mm);
                environment.intrinsics =
                    glm::vec4(fx, fy, frame_view.size.x * 0.5f, frame_view.size.y * 0.5f);
            }
            environment.exposure = settings.environment_exposure;
            environment.rotation_radians = glm::radians(settings.environment_rotation_degrees);
            environment.equirectangular_view = settings.equirectangular;
            environment.orthographic = frame_view.orthographic;
            environment.ortho_shear = frame_view.ortho_shear;
            return environment;
        }

        // Linear splat depth becomes the NDC depth meshes are tested against. Both
        // perspective and orthographic paths share the frame's resolved clip interval.
        void setLinearDepthBlitProjection(lfs::vis::VulkanDepthBlitParams& target,
                                          const bool orthographic,
                                          const float near_plane,
                                          const float far_plane) {
            target.orthographic = orthographic;
            target.near_plane = lfs::rendering::effectiveNearPlane(orthographic, near_plane);
            target.far_plane = lfs::rendering::effectiveFarPlane(far_plane);
        }

        // Per-frame mesh-pass payload (without depth blit). The Vulkan splat path
        // publishes this every frame so the viewport pass sees the current camera;
        // otherwise the mesh stays anchored to whichever frame last set it.
        [[nodiscard]] RenderingManager::VulkanMeshFrame populateMeshFrame(
            const FrameContext& frame_ctx,
            const RenderSettings& settings,
            const VulkanSplitViewParams& split_view_params,
            const std::shared_ptr<const std::filesystem::path>& environment_map_path,
            const std::shared_ptr<const lfs::core::SkyboxSHSnapshot>& learned_skybox) {
            RenderingManager::VulkanMeshFrame frame;
            const auto frame_view = frame_ctx.makeFrameView();
            frame.view_projection = frame_view.getProjectionMatrix() * frame_view.getViewMatrix();
            frame.camera_position = frame_view.translation;
            frame.orthographic = frame_view.orthographic;
            if (!frame_ctx.scene_state.meshes.empty()) {
                frame.depth_view = settings.depth_view;
                frame.depth_view_min = settings.depth_view_min;
                frame.depth_view_max = settings.depth_view_max;
                frame.depth_grayscale = settings.depth_visualization_mode == lfs::rendering::DepthVisualizationMode::Grayscale;
                frame.camera_backward = frame_view.rotation[2];
                frame.items = buildViewportMeshDrawItems(frame_ctx.scene_state, settings, frame.camera_backward);
            }

            frame.environment = makeEnvironmentParams(
                frame_view, settings, environment_map_path, learned_skybox,
                skyboxWorldToData(frame_ctx.scene_state));

            frame.split_view = split_view_params;

            return frame;
        }
    } // namespace

    // Shared raster fields for the live viewport and export. Callers then set positions,
    // colors, content revisions, and the deleted mask. No allocation.
    glm::mat4 fillPointCloudVulkanRequest(
        PointCloudVulkanRenderer::RenderRequest& vk_req,
        const lfs::rendering::PointCloudRenderRequest& pc_request,
        const RenderSettings& frame_settings) {
        const auto& frame = pc_request.frame_view;
        const glm::mat4 view = frame.getViewMatrix();
        const float near_plane = lfs::rendering::effectiveNearPlane(frame.orthographic, frame.near_plane);
        const glm::mat4 projection = lfs::rendering::createProjectionMatrix(
            frame.size, lfs::rendering::focalLengthToVFov(frame.focal_length_mm), frame.orthographic,
            frame.ortho_scale, near_plane, frame.far_plane);
        // OpenGL NDC is Y-up; Vulkan NDC is Y-down. Same clip flip as the mesh pass.
        glm::mat4 clip_y_flip(1.0f);
        clip_y_flip[1][1] = -1.0f;
        vk_req.model_transforms = pc_request.scene.model_transforms;
        vk_req.transform_indices = pc_request.scene.transform_indices.get();
        vk_req.node_visibility_mask = &pc_request.scene.node_visibility_mask;
        vk_req.selection_mask = pc_request.overlay.selection_mask.get();
        vk_req.preview_selection_mask = pc_request.overlay.transient_mask.mask;
        vk_req.selection_colors = &pc_request.overlay.selection_colors;
        vk_req.preview_selection_additive = pc_request.overlay.transient_mask.additive;
        if (const auto& box = pc_request.filters.crop_box) {
            vk_req.crop = PointCloudVulkanRenderer::CropBox{
                .to_local = box->transform,
                .min = box->min,
                .max = box->max,
                .inverse = pc_request.filters.crop_inverse,
                .desaturate = pc_request.filters.crop_desaturate};
        } else if (const auto& ellipsoid = pc_request.filters.crop_ellipsoid) {
            vk_req.crop_ellipsoid = PointCloudVulkanRenderer::CropEllipsoid{
                .to_local = ellipsoid->transform,
                .radii = ellipsoid->radii,
                .inverse = pc_request.filters.crop_inverse,
                .desaturate = pc_request.filters.crop_desaturate};
        } else if (const auto& polygon = pc_request.filters.crop_polygon) {
            vk_req.crop_polygon = PointCloudVulkanRenderer::CropPolygon{
                .to_local = polygon->transform,
                .vertices = polygon->vertices,
                .half_depth = polygon->half_depth,
                .inverse = pc_request.filters.crop_inverse,
                .desaturate = pc_request.filters.crop_desaturate};
        }
        // The depth filter is a separate volume: it composes with whichever crop is set.
        if (const auto& volume = pc_request.filters.view_volume) {
            vk_req.view_volume = PointCloudVulkanRenderer::ViewVolume{
                .to_local = volume->transform,
                .min = volume->min,
                .max = volume->max,
                .cull_outside = pc_request.filters.cull_outside_view_volume};
        }
        vk_req.view = view;
        vk_req.view_projection = clip_y_flip * projection * view;
        vk_req.size = frame.size;
        vk_req.pixel_geometry = {
            .storage_size = frame.size,
            .full_raster_size = frame.cameraSize(),
            .storage_origin = frame.subregion_origin,
        };
        vk_req.background_color = frame.background_color;
        vk_req.transparent_background = pc_request.transparent_background;
        vk_req.orthographic = frame.orthographic;
        vk_req.equirectangular = pc_request.render.equirectangular;
        vk_req.ortho_scale = frame.ortho_scale;
        vk_req.focal_y =
            lfs::core::fov2focal(lfs::rendering::focalLengthToVFovRad(frame.focal_length_mm), frame.size.y);
        vk_req.voxel_size = pc_request.render.voxel_size;
        vk_req.scaling_modifier = pc_request.render.scaling_modifier;
        vk_req.depth_view = frame_settings.depth_view;
        vk_req.depth_view_min = frame_settings.depth_view_min;
        vk_req.depth_view_max = frame_settings.depth_view_max;
        vk_req.depth_visualization_mode = frame_settings.depth_visualization_mode;
        return projection;
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::unpremultiplyRgbaToStraight(
        const std::shared_ptr<lfs::core::Tensor>& premul_rgba) {
        if (!premul_rgba || !premul_rgba->is_valid() || premul_rgba->ndim() != 3) {
            return premul_rgba;
        }
        lfs::core::Tensor cpu = premul_rgba->cpu().contiguous();
        const auto layout = lfs::rendering::detectImageLayout(cpu);
        if (cpu.dtype() == lfs::core::DataType::Float32 &&
            layout == lfs::rendering::ImageLayout::HWC && cpu.size(2) >= 4) {
            const std::size_t count = static_cast<std::size_t>(cpu.size(0)) * cpu.size(1);
            const std::size_t ch = static_cast<std::size_t>(cpu.size(2));
            float* p = cpu.ptr<float>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                const float a = std::clamp(p[idx * ch + 3], 0.0f, 1.0f);
                if (a <= 1e-6f) {
                    p[idx * ch + 0] = 0.0f;
                    p[idx * ch + 1] = 0.0f;
                    p[idx * ch + 2] = 0.0f;
                } else if (a < 1.0f) {
                    const float inv = 1.0f / a;
                    p[idx * ch + 0] = std::max(0.0f, p[idx * ch + 0] * inv);
                    p[idx * ch + 1] = std::max(0.0f, p[idx * ch + 1] * inv);
                    p[idx * ch + 2] = std::max(0.0f, p[idx * ch + 2] * inv);
                }
                p[idx * ch + 3] = a;
            }
            return std::make_shared<lfs::core::Tensor>(std::move(cpu));
        }
        if (cpu.dtype() == lfs::core::DataType::Float32 &&
            layout == lfs::rendering::ImageLayout::CHW && cpu.size(0) >= 4) {
            const std::size_t plane = static_cast<std::size_t>(cpu.size(1)) * cpu.size(2);
            float* p = cpu.ptr<float>();
            for (std::size_t idx = 0; idx < plane; ++idx) {
                const float a = std::clamp(p[3 * plane + idx], 0.0f, 1.0f);
                if (a <= 1e-6f) {
                    p[idx] = 0.0f;
                    p[plane + idx] = 0.0f;
                    p[2 * plane + idx] = 0.0f;
                } else if (a < 1.0f) {
                    const float inv = 1.0f / a;
                    p[idx] = std::max(0.0f, p[idx] * inv);
                    p[plane + idx] = std::max(0.0f, p[plane + idx] * inv);
                    p[2 * plane + idx] = std::max(0.0f, p[2 * plane + idx] * inv);
                }
                p[3 * plane + idx] = a;
            }
            return std::make_shared<lfs::core::Tensor>(std::move(cpu));
        }
        if (cpu.dtype() == lfs::core::DataType::UInt8 &&
            layout == lfs::rendering::ImageLayout::HWC && cpu.size(2) >= 4) {
            const std::size_t count = static_cast<std::size_t>(cpu.size(0)) * cpu.size(1);
            const std::size_t ch = static_cast<std::size_t>(cpu.size(2));
            uint8_t* p = cpu.ptr<uint8_t>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                const uint8_t a = p[idx * ch + 3];
                if (a == 0) {
                    p[idx * ch + 0] = 0;
                    p[idx * ch + 1] = 0;
                    p[idx * ch + 2] = 0;
                } else if (a < 255) {
                    const float inv = 255.0f / static_cast<float>(a);
                    for (std::size_t c = 0; c < 3; ++c) {
                        p[idx * ch + c] = static_cast<uint8_t>(
                            std::clamp(std::lround(static_cast<float>(p[idx * ch + c]) * inv), 0L, 255L));
                    }
                }
            }
            return std::make_shared<lfs::core::Tensor>(std::move(cpu));
        }
        return premul_rgba;
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::premultiplyRgba(
        const std::shared_ptr<lfs::core::Tensor>& straight_rgba) {
        if (!straight_rgba || !straight_rgba->is_valid() || straight_rgba->ndim() != 3) {
            return straight_rgba;
        }
        lfs::core::Tensor cpu = straight_rgba->cpu().contiguous();
        const auto layout = lfs::rendering::detectImageLayout(cpu);
        if (cpu.dtype() == lfs::core::DataType::Float32 &&
            layout == lfs::rendering::ImageLayout::HWC && cpu.size(2) >= 4) {
            const std::size_t count = static_cast<std::size_t>(cpu.size(0)) * cpu.size(1);
            const std::size_t ch = static_cast<std::size_t>(cpu.size(2));
            float* p = cpu.ptr<float>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                const float a = std::clamp(p[idx * ch + 3], 0.0f, 1.0f);
                p[idx * ch + 0] = std::max(0.0f, p[idx * ch + 0]) * a;
                p[idx * ch + 1] = std::max(0.0f, p[idx * ch + 1]) * a;
                p[idx * ch + 2] = std::max(0.0f, p[idx * ch + 2]) * a;
                p[idx * ch + 3] = a;
            }
            return std::make_shared<lfs::core::Tensor>(std::move(cpu));
        }
        if (cpu.dtype() == lfs::core::DataType::Float32 &&
            layout == lfs::rendering::ImageLayout::CHW && cpu.size(0) >= 4) {
            const std::size_t plane = static_cast<std::size_t>(cpu.size(1)) * cpu.size(2);
            float* p = cpu.ptr<float>();
            for (std::size_t idx = 0; idx < plane; ++idx) {
                const float a = std::clamp(p[3 * plane + idx], 0.0f, 1.0f);
                p[idx] = std::max(0.0f, p[idx]) * a;
                p[plane + idx] = std::max(0.0f, p[plane + idx]) * a;
                p[2 * plane + idx] = std::max(0.0f, p[2 * plane + idx]) * a;
                p[3 * plane + idx] = a;
            }
            return std::make_shared<lfs::core::Tensor>(std::move(cpu));
        }
        if (cpu.dtype() == lfs::core::DataType::UInt8 &&
            layout == lfs::rendering::ImageLayout::HWC && cpu.size(2) >= 4) {
            const std::size_t count = static_cast<std::size_t>(cpu.size(0)) * cpu.size(1);
            const std::size_t ch = static_cast<std::size_t>(cpu.size(2));
            uint8_t* p = cpu.ptr<uint8_t>();
            for (std::size_t idx = 0; idx < count; ++idx) {
                const float a = static_cast<float>(p[idx * ch + 3]) / 255.0f;
                for (std::size_t c = 0; c < 3; ++c) {
                    p[idx * ch + c] = static_cast<uint8_t>(
                        std::clamp(std::lround(static_cast<float>(p[idx * ch + c]) * a), 0L, 255L));
                }
            }
            return std::make_shared<lfs::core::Tensor>(std::move(cpu));
        }
        return straight_rgba;
    }

    std::shared_ptr<lfs::core::Tensor> RenderingManager::composeSplitViewCpu(
        const VulkanSplitViewParams& params, const glm::ivec2& output_size) {
        return composeSplitViewCpuImpl(params, output_size);
    }

    RenderingManager::ShownInputLut RenderingManager::shownInputLut() const {
        const auto* const manager = services().trainerOrNull();
        const auto* const trainer = manager ? manager->getTrainer() : nullptr;
        if (trainer) {
            if (auto config = trainer->getGTLoadConfigSnapshot(); config.dataset_loaded)
                return {.lut = std::move(config.input_lut), .error = {}};
        }
        const auto* const params = services().paramsOrNull();
        const std::string spec = trainer  ? trainer->getParams().dataset.loading_params.input_lut
                                 : params ? params->copyDatasetConfig().loading_params.input_lut
                                          : std::string{};

        const auto now = std::chrono::steady_clock::now();
        std::lock_guard lock(untrained_input_lut_mutex_);
        auto& known = untrained_input_lut_;
        if (known.spec != spec || (!known.shown.error.empty() && now - known.resolved_at >= GT_COMPARISON_IMAGE_RETRY_COOLDOWN)) {
            known.spec = spec;
            known.resolved_at = now;
            try {
                known.shown = {.lut = lfs::io::video::loadInputLut(spec), .error = {}};
            } catch (const std::exception& e) {
                // LFS-CENSUS-OK(empty-catch): shown as the error of the GT comparison
                known.shown = {.lut = nullptr, .error = std::format("Cannot use the input LUT: {}", e.what())};
            }
        }
        return known.shown;
    }

    bool RenderingManager::gtRequestMatches(const GTComparisonImageJobRequest& lhs,
                                            const GTComparisonImageJobRequest& rhs) {
        return lhs.camera_uid == rhs.camera_uid &&
               lhs.camera_view_index == rhs.camera_view_index &&
               lhs.mode == rhs.mode &&
               lhs.image_path == rhs.image_path &&
               inputLutHash(lhs.input_lut) == inputLutHash(rhs.input_lut) &&
               lhs.image_size == rhs.image_size &&
               lhs.undistort_requested == rhs.undistort_requested &&
               lhs.depth_visualization_mode == rhs.depth_visualization_mode &&
               lhs.background_color == rhs.background_color;
    }

    bool RenderingManager::gtCacheEntryMatches(const GTComparisonImageCacheEntry& entry,
                                               const GTComparisonImageJobRequest& request) {
        return entry.camera_uid == request.camera_uid &&
               entry.camera_view_index == request.camera_view_index &&
               entry.mode == request.mode &&
               entry.image_path == request.image_path &&
               entry.input_lut_hash == inputLutHash(request.input_lut) &&
               entry.image_size == request.image_size &&
               entry.undistort_requested == request.undistort_requested &&
               entry.depth_visualization_mode == request.depth_visualization_mode &&
               entry.background_color == request.background_color;
    }

    void RenderingManager::insertGTComparisonImageCacheEntry(
        const GTComparisonImageJobRequest& request,
        std::shared_ptr<lfs::core::Tensor> image,
        std::string error,
        const std::chrono::steady_clock::time_point now) {
        const auto same_key = [&request](const GTComparisonImageCacheEntry& entry) {
            return gtCacheEntryMatches(entry, request);
        };
        const bool image_valid = image && image->is_valid();
        assert(!image_valid || image->device() == lfs::core::Device::CPU);
        const std::size_t image_bytes = image_valid ? image->bytes() : 0;
        auto entry = std::find_if(gt_comparison_image_cache_.begin(),
                                  gt_comparison_image_cache_.end(),
                                  same_key);
        if (entry != gt_comparison_image_cache_.end()) {
            gt_comparison_image_cache_bytes_ -= entry->image && entry->image->is_valid()
                                                    ? entry->image->bytes()
                                                    : 0;
            *entry = {
                .camera_uid = request.camera_uid,
                .camera_view_index = request.camera_view_index,
                .mode = request.mode,
                .undistort_requested = request.undistort_requested,
                .image_path = request.image_path,
                .input_lut_hash = inputLutHash(request.input_lut),
                .image_size = request.image_size,
                .depth_visualization_mode = request.depth_visualization_mode,
                .background_color = request.background_color,
                .image = std::move(image),
                .error = std::move(error),
                .failure_time = image_valid ? std::chrono::steady_clock::time_point{} : now,
                .last_used = now};
        } else {
            gt_comparison_image_cache_.push_back({.camera_uid = request.camera_uid,
                                                  .camera_view_index = request.camera_view_index,
                                                  .mode = request.mode,
                                                  .undistort_requested = request.undistort_requested,
                                                  .image_path = request.image_path,
                                                  .input_lut_hash = inputLutHash(request.input_lut),
                                                  .image_size = request.image_size,
                                                  .depth_visualization_mode = request.depth_visualization_mode,
                                                  .background_color = request.background_color,
                                                  .image = std::move(image),
                                                  .error = std::move(error),
                                                  .failure_time = image_valid ? std::chrono::steady_clock::time_point{} : now,
                                                  .last_used = now});
        }
        gt_comparison_image_cache_bytes_ += image_bytes;

        while (gt_comparison_image_cache_.size() > GT_COMPARISON_IMAGE_CACHE_MAX_ENTRIES ||
               gt_comparison_image_cache_bytes_ > GT_COMPARISON_IMAGE_CACHE_MAX_BYTES) {
            const auto lru = std::min_element(
                gt_comparison_image_cache_.begin(),
                gt_comparison_image_cache_.end(),
                [](const auto& lhs, const auto& rhs) { return lhs.last_used < rhs.last_used; });
            gt_comparison_image_cache_bytes_ -= lru->image && lru->image->is_valid()
                                                    ? lru->image->bytes()
                                                    : 0;
            gt_comparison_image_cache_.erase(lru);
        }
        gt_comparison_image_cache_generation_.fetch_add(1, std::memory_order_release);
    }

    namespace {
        template <typename CacheList>
        [[nodiscard]] std::shared_ptr<lfs::core::Tensor> findRetainedGTComparisonImage(
            const CacheList& cache,
            const int camera_uid,
            const int camera_view_index,
            const std::filesystem::path& image_path) {
            const typename CacheList::value_type* stale = nullptr;
            for (const auto& entry : cache) {
                if (entry.image && entry.image->is_valid() &&
                    entry.camera_uid == camera_uid &&
                    entry.camera_view_index == camera_view_index &&
                    entry.image_path == image_path &&
                    (!stale || stale->last_used < entry.last_used)) {
                    stale = &entry;
                }
            }
            return stale ? stale->image : std::shared_ptr<lfs::core::Tensor>{};
        }

        [[nodiscard]] std::optional<glm::ivec2> tensorImageSize(
            const std::shared_ptr<lfs::core::Tensor>& image) {
            if (!image || !image->is_valid()) {
                return std::nullopt;
            }
            const auto layout = lfs::rendering::detectImageLayout(*image);
            if (layout == lfs::rendering::ImageLayout::Unknown) {
                return std::nullopt;
            }
            return glm::ivec2{
                lfs::rendering::imageWidth(*image, layout),
                lfs::rendering::imageHeight(*image, layout)};
        }
    } // namespace

    template <bool Mutate, typename Self>
    RenderingManager::GTComparisonImageLookup RenderingManager::evaluateGTComparisonImageLookup(
        Self& self,
        GTComparisonImageJobRequest request,
        const std::chrono::steady_clock::time_point now,
        bool& queued) {
        const auto request_matches = [](const GTComparisonImageJobRequest& lhs,
                                        const GTComparisonImageJobRequest& rhs) {
            return gtRequestMatches(lhs, rhs);
        };
        const auto cache_matches = [&request](const GTComparisonImageCacheEntry& entry) {
            return gtCacheEntryMatches(entry, request);
        };

        queued = false;
        GTComparisonImageLookup result;
        const int request_camera_uid = request.camera_uid;
        const int request_camera_view_index = request.camera_view_index;
        const std::filesystem::path request_image_path = request.image_path;

        std::lock_guard lock(self.gt_comparison_image_mutex_);
        auto cache_entry = std::find_if(self.gt_comparison_image_cache_.begin(),
                                        self.gt_comparison_image_cache_.end(),
                                        cache_matches);
        const bool cache_hit = cache_entry != self.gt_comparison_image_cache_.end();
        if constexpr (Mutate) {
            if (cache_hit) {
                cache_entry->last_used = now;
            }
        }

        const bool same_as_pending =
            self.pending_gt_comparison_image_request_ &&
            request_matches(*self.pending_gt_comparison_image_request_, request);
        const bool same_as_active =
            self.active_gt_comparison_image_request_ &&
            request_matches(*self.active_gt_comparison_image_request_, request);
        const bool promotes_active =
            same_as_active &&
            (self.active_gt_comparison_image_is_prefetch_ ||
             self.active_gt_comparison_image_request_->generation !=
                 self.gt_comparison_image_request_generation_);
        if constexpr (Mutate) {
            if (promotes_active) {
                self.active_gt_comparison_image_is_prefetch_ = false;
                self.active_gt_comparison_image_request_->generation =
                    ++self.gt_comparison_image_request_generation_;
                self.pending_gt_comparison_image_request_.reset();
            }
        }

        const bool effective_same_as_pending =
            Mutate ? same_as_pending : (same_as_pending && !promotes_active);
        const bool current_request_pending =
            Mutate ? self.pending_gt_comparison_image_request_.has_value()
                   : (self.pending_gt_comparison_image_request_.has_value() && !promotes_active);
        const bool current_request_active =
            (!Mutate && promotes_active) ||
            (self.active_gt_comparison_image_request_ &&
             !self.active_gt_comparison_image_is_prefetch_ &&
             self.active_gt_comparison_image_request_->generation ==
                 self.gt_comparison_image_request_generation_);
        const bool retry_failed =
            cache_hit && (!cache_entry->image || !cache_entry->image->is_valid()) &&
            cache_entry->failure_time.time_since_epoch().count() != 0 &&
            now - cache_entry->failure_time >= GT_COMPARISON_IMAGE_RETRY_COOLDOWN;

        if (cache_hit && !retry_failed) {
            if constexpr (Mutate) {
                if (current_request_pending || current_request_active) {
                    ++self.gt_comparison_image_request_generation_;
                    self.pending_gt_comparison_image_request_.reset();
                }
            }
            result.image = cache_entry->image;
            result.error = cache_entry->error;
            result.status = result.image && result.image->is_valid()
                                ? GTComparisonImageStatus::Ready
                                : GTComparisonImageStatus::Failed;
            return result;
        }

        if (retry_failed && (effective_same_as_pending || current_request_active)) {
            result.error = cache_entry->error;
            result.status = GTComparisonImageStatus::Failed;
            return result;
        }

        if (retry_failed) {
            if constexpr (Mutate) {
                request.generation = ++self.gt_comparison_image_request_generation_;
                request.queued_at = now;
                self.pending_gt_comparison_image_request_ = std::move(request);
                queued = true;
            }
            result.error = cache_entry->error;
            result.status = GTComparisonImageStatus::Failed;
            return result;
        }

        bool has_in_flight = false;
        std::chrono::steady_clock::time_point in_flight_queued_at{};
        if (!effective_same_as_pending && !current_request_active) {
            auto prefetch = std::find_if(self.prefetch_gt_comparison_image_requests_.begin(),
                                         self.prefetch_gt_comparison_image_requests_.end(),
                                         [&request_matches, &request](const auto& candidate) {
                                             return request_matches(candidate, request);
                                         });
            if constexpr (Mutate) {
                if (prefetch != self.prefetch_gt_comparison_image_requests_.end()) {
                    request = std::move(*prefetch);
                    self.prefetch_gt_comparison_image_requests_.erase(prefetch);
                }
                request.generation = ++self.gt_comparison_image_request_generation_;
                if (request.queued_at.time_since_epoch().count() == 0) {
                    request.queued_at = now;
                }
                in_flight_queued_at = request.queued_at;
                self.pending_gt_comparison_image_request_ = std::move(request);
                queued = true;
            } else {
                in_flight_queued_at =
                    (prefetch != self.prefetch_gt_comparison_image_requests_.end() &&
                     prefetch->queued_at.time_since_epoch().count() != 0)
                        ? prefetch->queued_at
                        : now;
            }
            has_in_flight = true;
        } else if (effective_same_as_pending && self.pending_gt_comparison_image_request_) {
            has_in_flight = true;
            in_flight_queued_at = self.pending_gt_comparison_image_request_->queued_at;
        } else if (current_request_active && same_as_active && self.active_gt_comparison_image_request_) {
            has_in_flight = true;
            in_flight_queued_at = self.active_gt_comparison_image_request_->queued_at;
        }

        result.status = GTComparisonImageStatus::Loading;
        if (!cache_hit) {
            // Only an earlier image of the SAME camera, at any resolution,
            // may stand in while the request is in flight: another camera's
            // ground truth beside this camera's render reads as a misaligned frame.
            if (auto retained = findRetainedGTComparisonImage(
                    self.gt_comparison_image_cache_,
                    request_camera_uid,
                    request_camera_view_index,
                    request_image_path)) {
                result.stale_image = std::move(retained);
            }
        }
        result.grace_elapsed = !has_in_flight ||
                               in_flight_queued_at.time_since_epoch().count() == 0 ||
                               now - in_flight_queued_at >= GT_COMPARISON_IMAGE_GRACE_PERIOD;
        return result;
    }

    std::optional<RenderingManager::GTComparisonImageJobRequest>
    RenderingManager::buildGTComparisonImageRequest(
        const int camera_uid,
        const int active_view_index,
        const lfs::core::Camera& active_camera,
        const glm::ivec2 preview_gt_size,
        const RenderSettings& settings,
        std::shared_ptr<lfs::core::Camera> camera_ref,
        std::shared_ptr<lfs::io::PipelinedImageLoader> image_loader,
        std::shared_ptr<const lfs::io::video::CubeLut> input_lut) {
        const GTComparisonMode gt_mode = settings.gt_comparison_mode;
        GTComparisonImageJobRequest request{};
        request.camera_uid = camera_uid;
        request.camera_view_index = active_view_index;
        request.mode = gt_mode;
        request.preview_max_dimension = std::max(preview_gt_size.x, preview_gt_size.y);
        request.image_size = preview_gt_size;
        request.camera = std::move(camera_ref);
        request.image_loader = std::move(image_loader);
        if (gtComparisonUsesRGBReference(gt_mode)) {
            if (active_camera.image_path().empty() || !active_camera.has_image()) {
                return std::nullopt;
            }
            request.image_path = active_camera.image_path();
            request.input_lut = std::move(input_lut);
            request.undistort_requested =
                active_camera.is_undistort_precomputed() &&
                (lfs::core::is_view(active_camera.undistort_params()) ||
                 active_camera.camera_model_type() != lfs::core::CameraModelType::EQUIRECTANGULAR);
            request.depth_visualization_mode = settings.depth_visualization_mode;
            request.background_color = settings.background_color;
        } else if (gt_mode == GTComparisonMode::Depth) {
            if (!active_camera.has_depth()) {
                return std::nullopt;
            }
            request.image_path = active_camera.depth_path();
            request.undistort_requested =
                active_camera.camera_model_type() != lfs::core::CameraModelType::EQUIRECTANGULAR &&
                active_camera.is_undistort_precomputed() && !active_camera.is_undistort_prepared();
            request.depth_visualization_mode = settings.depth_visualization_mode;
            request.background_color = settings.background_color;
        } else {
            if (!active_camera.has_normal()) {
                return std::nullopt;
            }
            request.image_path = active_camera.normal_path();
            request.undistort_requested =
                active_camera.camera_model_type() != lfs::core::CameraModelType::EQUIRECTANGULAR &&
                active_camera.is_undistort_precomputed() && !active_camera.is_undistort_prepared();
        }
        if (request.undistort_requested) {
            request.undistort_params = active_camera.undistort_params();
        }
        return request;
    }

    RenderingManager::GTComparisonImageLookup RenderingManager::getOrQueueGTComparisonImage(
        GTComparisonImageJobRequest request) {
        bool queued = false;
        const auto result = evaluateGTComparisonImageLookup<true>(
            *this, std::move(request), std::chrono::steady_clock::now(), queued);
        if (queued) {
            gt_comparison_image_cv_.notify_one();
        }
        return result;
    }

    RenderingManager::GTComparisonImageLookup RenderingManager::peekGTComparisonImage(
        const GTComparisonImageJobRequest& request) const {
        bool queued = false;
        return evaluateGTComparisonImageLookup<false>(
            *this, request, std::chrono::steady_clock::now(), queued);
    }

    std::pair<glm::ivec2, bool> RenderingManager::resolveGTComparisonDisplayContentSize(
        const int camera_uid,
        const int active_view_index,
        const lfs::core::Camera& active_camera,
        const glm::ivec2 gt_output_size) const {
        const glm::ivec2 preview_gt_size = detail::gtComparisonPreviewSize(active_camera, gt_output_size);
        auto input_lut = gtComparisonUsesRGBReference(settings_.gt_comparison_mode) ? shownInputLut() : ShownInputLut{};
        if (!input_lut.error.empty()) {
            return {preview_gt_size, true};
        }
        const auto probe = buildGTComparisonImageRequest(
            camera_uid, active_view_index, active_camera, preview_gt_size, settings_, {}, {}, std::move(input_lut.lut));
        if (!probe) {
            return {preview_gt_size, true};
        }
        const auto lookup = peekGTComparisonImage(*probe);
        if (lookup.status == GTComparisonImageStatus::Ready) {
            if (const auto size = tensorImageSize(lookup.image)) {
                return {*size, false};
            }
        } else if (lookup.status == GTComparisonImageStatus::Loading &&
                   lookup.stale_image && !lookup.grace_elapsed) {
            if (const auto size = tensorImageSize(lookup.stale_image)) {
                return {*size, true};
            }
        }
        return {preview_gt_size, true};
    }

    void RenderingManager::queueGTComparisonImagePrefetch(GTComparisonImageJobRequest request) {
        const auto request_matches = [](const GTComparisonImageJobRequest& lhs,
                                        const GTComparisonImageJobRequest& rhs) {
            return gtRequestMatches(lhs, rhs);
        };
        const auto now = std::chrono::steady_clock::now();
        bool queued = false;
        {
            std::lock_guard lock(gt_comparison_image_mutex_);
            if (request.image_size.x <= 0 || request.image_size.y <= 0) {
                return;
            }
            const std::size_t request_bytes = gt_comparison_detail::previewBytes(request.image_size);
            // Keep at least the current request and one neighbor resident. A pending
            // current request is not in the cache yet, so reserve its final uint8 size
            // while deciding whether to enqueue this prefetch.
            std::size_t reserved_current_bytes = 0;
            if (pending_gt_comparison_image_request_) {
                const auto& current = *pending_gt_comparison_image_request_;
                reserved_current_bytes = gt_comparison_detail::previewBytes(current.image_size);
            }
            if (!gt_comparison_detail::prefetchFits(gt_comparison_image_cache_bytes_,
                                                    reserved_current_bytes,
                                                    request_bytes,
                                                    GT_COMPARISON_IMAGE_CACHE_MAX_BYTES)) {
                return;
            }
            const auto cache_hit = std::find_if(
                gt_comparison_image_cache_.begin(),
                gt_comparison_image_cache_.end(),
                [&request](const auto& entry) {
                    return gtCacheEntryMatches(entry, request);
                });
            const bool in_cache = cache_hit != gt_comparison_image_cache_.end();
            const bool same_as_pending =
                pending_gt_comparison_image_request_ &&
                request_matches(*pending_gt_comparison_image_request_, request);
            const bool same_as_active =
                active_gt_comparison_image_request_ &&
                request_matches(*active_gt_comparison_image_request_, request);
            const bool same_as_prefetch = std::any_of(
                prefetch_gt_comparison_image_requests_.begin(),
                prefetch_gt_comparison_image_requests_.end(),
                [&request_matches, &request](const auto& candidate) {
                    return request_matches(candidate, request);
                });
            if (!in_cache && !same_as_pending && !same_as_active && !same_as_prefetch) {
                request.queued_at = now;
                if (prefetch_gt_comparison_image_requests_.size() >=
                    GT_COMPARISON_IMAGE_PREFETCH_MAX_ENTRIES) {
                    prefetch_gt_comparison_image_requests_.pop_front();
                }
                prefetch_gt_comparison_image_requests_.push_back(std::move(request));
                queued = true;
            }
        }
        if (queued) {
            gt_comparison_image_cv_.notify_one();
        }
    }

    void RenderingManager::invalidateGTComparisonImageCache() {
        {
            std::lock_guard lock(gt_comparison_image_mutex_);
            ++gt_comparison_image_request_generation_;
            gt_comparison_image_cache_.clear();
            gt_comparison_image_cache_bytes_ = 0;
            gt_comparison_image_cache_generation_.fetch_add(1, std::memory_order_release);
            pending_gt_comparison_image_request_.reset();
            active_gt_comparison_image_request_.reset();
            active_gt_comparison_image_is_prefetch_ = false;
            prefetch_gt_comparison_image_requests_.clear();
            gt_comparison_cuda_image_.reset();
            gt_comparison_cuda_source_ = nullptr;
            gt_comparison_cuda_generation_ = 0;
            gt_comparison_cuda_camera_uid_ = -1;
            gt_comparison_cuda_size_ = {0, 0};
            gt_comparison_cuda_undistorted_ = false;
            split_left_source_ = nullptr;
            split_left_source_size_ = {0, 0};
            split_left_source_camera_uid_ = -1;
            split_left_source_undistorted_ = false;
            split_left_image_generation_ = 0;
            split_right_source_size_ = {0, 0};
            split_right_image_generation_ = 0;
            gt_comparison_loading_placeholder_.reset();
            gt_comparison_failed_placeholder_.reset();
        }
        {
            std::lock_guard lut_lock(untrained_input_lut_mutex_);
            untrained_input_lut_ = {};
        }
    }

    void RenderingManager::gtComparisonImageWorkerLoop(const std::stop_token stop_token) {
        if (const cudaError_t err = cudaStreamCreateWithFlags(
                &gt_comparison_worker_stream_, cudaStreamNonBlocking);
            err != cudaSuccess) {
            LOG_ERROR("GT comparison worker stream creation failed ({}); GT image worker disabled",
                      cudaGetErrorString(err));
            return;
        }
        const cudaStream_t worker_stream = gt_comparison_worker_stream_;
        std::optional<lfs::core::CUDAStreamGuard> worker_stream_guard;
        if (worker_stream) {
            worker_stream_guard.emplace(worker_stream);
        }
        const auto release_worker_stream = [this]() {
            if (gt_comparison_worker_stream_) {
                (void)cudaStreamSynchronize(gt_comparison_worker_stream_);
                lfs::core::CudaMemoryPool::instance().release_stream(gt_comparison_worker_stream_);
                (void)cudaStreamDestroy(gt_comparison_worker_stream_);
                gt_comparison_worker_stream_ = nullptr;
            }
        };
        while (true) {
            GTComparisonImageJobRequest request;
            bool is_prefetch = false;
            {
                std::unique_lock lock(gt_comparison_image_mutex_);
                gt_comparison_image_cv_.wait(lock, stop_token, [this] {
                    return pending_gt_comparison_image_request_.has_value() ||
                           !prefetch_gt_comparison_image_requests_.empty();
                });
                if (stop_token.stop_requested()) {
                    pending_gt_comparison_image_request_.reset();
                    prefetch_gt_comparison_image_requests_.clear();
                    active_gt_comparison_image_request_.reset();
                    active_gt_comparison_image_is_prefetch_ = false;
                    worker_stream_guard.reset();
                    release_worker_stream();
                    return;
                }

                if (pending_gt_comparison_image_request_) {
                    request = std::move(*pending_gt_comparison_image_request_);
                    pending_gt_comparison_image_request_.reset();
                } else {
                    request = std::move(prefetch_gt_comparison_image_requests_.back());
                    prefetch_gt_comparison_image_requests_.pop_back();
                    is_prefetch = true;
                }
                active_gt_comparison_image_request_ = request;
                active_gt_comparison_image_is_prefetch_ = is_prefetch;
            }

            std::shared_ptr<lfs::core::Tensor> image;
            std::string error;
            try {
                lfs::core::Tensor gt_tensor;
                if (gtComparisonUsesRGBReference(request.mode)) {
                    // The loader undistorts ahead of the LUT, as for training.
                    const auto* const undistort = request.undistort_requested ? &request.undistort_params : nullptr;
                    if (request.image_loader) {
                        // The training loader's byte cache is bounded and keyed by plain
                        // path (original bytes training reuses), so writing it is fine;
                        // skip_blob_cache below guards only CacheLoader's unbounded
                        // per-preview-size re-encode caches.
                        lfs::io::LoadParams params;
                        params.resize_factor = -1;
                        params.max_width = request.preview_max_dimension;
                        params.cuda_stream = worker_stream;
                        params.undistort = undistort;
                        params.output_uint8 = true;
                        params.input_lut = request.input_lut;
                        gt_tensor = request.image_loader->load_image_immediate(request.image_path, params);
                    } else {
                        gt_tensor = lfs::core::load_image_cached({.path = request.image_path,
                                                                  .resize_factor = -1,
                                                                  .max_width = request.preview_max_dimension,
                                                                  .stream = worker_stream,
                                                                  .undistort = undistort,
                                                                  .output_uint8 = true,
                                                                  .skip_blob_cache = true,
                                                                  .input_lut = request.input_lut});
                    }
                }
                if (gtComparisonUsesRGBReference(request.mode)) {
                    if (gt_tensor.is_valid() && gt_tensor.ndim() == 3) {
                        const auto gt_layout = lfs::rendering::detectImageLayout(gt_tensor);
                        if (gt_layout != lfs::rendering::ImageLayout::Unknown) {
                            gt_tensor = lfs::rendering::flipImageVertical(gt_tensor, gt_layout);
                            // Static GT display images must be decoupled from the CUDA pool
                            // while training can recycle device buffers mid-frame.
                            gt_tensor = gt_tensor.cpu();
                            image = std::make_shared<lfs::core::Tensor>(std::move(gt_tensor));
                            image = resizeChwDisplayTensor(image, request.image_size);
                        }
                    }
                } else if (request.camera) {
                    if (request.mode == GTComparisonMode::Depth) {
                        auto depth = request.camera->read_depth_prior(
                            -1, request.preview_max_dimension);
                        if (depth.is_valid() && depth.ndim() == 2) {
                            if (request.undistort_requested) {
                                const auto scaled = lfs::core::prepare_undistort_params(
                                    request.undistort_params,
                                    static_cast<int>(depth.shape()[1]),
                                    static_cast<int>(depth.shape()[0]),
                                    1,
                                    request.preview_max_dimension);
                                depth = lfs::core::undistort_depth_area(depth, scaled, worker_stream);
                            }
                            image = makeDepthDisplayTensor(
                                depth, request.depth_visualization_mode, request.background_color);
                            image = resizeChwDisplayTensor(image, request.image_size);
                            if (image) {
                                auto flipped = lfs::rendering::flipImageVertical(
                                    *image, lfs::rendering::ImageLayout::CHW);
                                image = std::make_shared<lfs::core::Tensor>(std::move(flipped));
                            }
                        }
                    } else {
                        auto normal = request.camera->read_normal_prior(
                            -1, request.preview_max_dimension, lfs::core::Camera::NormalPriorDecode{});
                        if (normal.is_valid() && normal.ndim() == 3) {
                            const auto normal_layout = lfs::rendering::detectImageLayout(normal);
                            if (request.undistort_requested &&
                                normal_layout != lfs::rendering::ImageLayout::Unknown) {
                                const auto scaled = lfs::core::prepare_undistort_params(
                                    request.undistort_params,
                                    lfs::rendering::imageWidth(normal, normal_layout),
                                    lfs::rendering::imageHeight(normal, normal_layout),
                                    1,
                                    request.preview_max_dimension);
                                normal = lfs::core::undistort_normal_area(normal, scaled, worker_stream);
                            }
                            image = makeNormalDisplayTensor(normal);
                            image = resizeChwDisplayTensor(image, request.image_size);
                            if (image) {
                                auto flipped = lfs::rendering::flipImageVertical(
                                    *image, lfs::rendering::ImageLayout::CHW);
                                image = std::make_shared<lfs::core::Tensor>(std::move(flipped));
                            }
                        }
                    }
                }
                if (worker_stream) {
                    if (const cudaError_t err = cudaStreamSynchronize(worker_stream);
                        err != cudaSuccess) {
                        throw std::runtime_error(
                            std::string("GT comparison worker CUDA sync failed: ") +
                            cudaGetErrorString(err));
                    }
                }
                image = gt_comparison_detail::convertDisplayTensorToUInt8(image);
                if (!image || !image->is_valid()) {
                    image.reset();
                    error = gtComparisonUsesRGBReference(request.mode)
                                ? "RGB GT comparison could not load the source image"
                            : request.mode == GTComparisonMode::Depth
                                ? "Depth GT comparison could not load the camera depth map"
                                : "Normal GT comparison could not load the camera normal map";
                }
            } catch (const std::exception& e) {
                image.reset();
                error = std::format("RGB GT comparison image load failed: {}", e.what());
                LOG_WARN("{}", error);
            } catch (...) {
                image.reset();
                error = "RGB GT comparison image load failed with an unknown error";
                LOG_WARN("{}", error);
            }

            bool applied = false;
            {
                std::lock_guard lock(gt_comparison_image_mutex_);
                const auto request_matches = [](const GTComparisonImageJobRequest& lhs,
                                                const GTComparisonImageJobRequest& rhs) {
                    return gtRequestMatches(lhs, rhs);
                };
                const bool active_request_matches =
                    active_gt_comparison_image_request_ &&
                    request_matches(*active_gt_comparison_image_request_, request);
                const bool completed_as_prefetch = active_gt_comparison_image_is_prefetch_;
                const bool current_request_is_valid =
                    active_request_matches && !completed_as_prefetch &&
                    active_gt_comparison_image_request_->generation ==
                        gt_comparison_image_request_generation_;
                if (!stop_token.stop_requested() && active_request_matches &&
                    (completed_as_prefetch || current_request_is_valid)) {
                    insertGTComparisonImageCacheEntry(
                        request, std::move(image), std::move(error), std::chrono::steady_clock::now());
                    if (completed_as_prefetch && pending_gt_comparison_image_request_ &&
                        request_matches(*pending_gt_comparison_image_request_, request)) {
                        pending_gt_comparison_image_request_.reset();
                        applied = true;
                    } else if (!completed_as_prefetch) {
                        applied = true;
                    }
                }
                if (active_request_matches) {
                    active_gt_comparison_image_request_.reset();
                    active_gt_comparison_image_is_prefetch_ = false;
                }
            }

            if (applied) {
                markDirty(DirtyFlag::SPLIT_VIEW, lfs::vis::FrameReason::SettingsChange);
            }
        }
    }

    std::expected<RenderingManager::SelectionCandidateMask, std::string>
    RenderingManager::buildVksplatSelectionMask(
        SceneManager& scene_manager,
        const lfs::rendering::FrameView& frame_view,
        const bool equirectangular,
        const VksplatSelectionMaskShape shape,
        const std::vector<glm::vec4>& primitives,
        const std::vector<glm::vec2>& polygon_vertices,
        std::uint32_t* const picked_ring_id_out,
        const std::optional<lfs::rendering::BoundingBox>& view_volume,
        const lfs::core::Tensor* const eligibility_mask,
        const std::optional<SplitViewPanelId> panel) {
        LOG_TIMER("RenderingManager::buildVksplatSelectionMask");
        const auto settings = getSettings();
        if (!lfs::rendering::isVkSplatBackend(settings.raster_backend)) {
            return std::unexpected("VkSplat selection query is available only when a VkSplat backend is active");
        }
        if (!last_vulkan_context_) {
            return std::unexpected("VkSplat selection query requires an active Vulkan context");
        }
        if (!last_vulkan_context_->externalMemoryInteropEnabled()) {
            return std::unexpected("VkSplat selection query requires CUDA/Vulkan external-memory interop");
        }
        // Point-cloud mode renders with a separate graphics pipeline, but selection
        // still needs the same projected-center mask. Let it use the GPU query
        // instead of falling back to SelectionService's CPU screen-position pass.
        const bool polygon_mode = (shape == VksplatSelectionMaskShape::Polygon);
        if (polygon_mode) {
            if (polygon_vertices.size() < 3) {
                return std::unexpected("VkSplat polygon selection requires at least 3 vertices");
            }
        } else if (primitives.empty()) {
            return std::unexpected("VkSplat selection query requires at least one primitive");
        }

        auto render_lock = acquireLiveModelRenderLock(&scene_manager);
        auto scene_state = buildSelectionRenderState(scene_manager, true, panel);
        const lfs::core::SplatData* const model = scene_state.combined_model;
        if (!hasRenderableGaussians(model)) {
            return std::unexpected("VkSplat selection query found no renderable Gaussian model");
        }
        if (!validateSelectionTransformMapping(scene_state)) {
            return std::unexpected("VkSplat selection query cannot evaluate multi-node scene without valid transform indices");
        }

        if (!vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
        }

        const auto map_shape = [](const VksplatSelectionMaskShape value) {
            switch (value) {
            case VksplatSelectionMaskShape::Brush:
                return VksplatViewportRenderer::SelectionMaskShape::Brush;
            case VksplatSelectionMaskShape::Rectangle:
                return VksplatViewportRenderer::SelectionMaskShape::Rectangle;
            case VksplatSelectionMaskShape::Polygon:
                return VksplatViewportRenderer::SelectionMaskShape::Polygon;
            case VksplatSelectionMaskShape::Ring:
                return VksplatViewportRenderer::SelectionMaskShape::Ring;
            }
            return VksplatViewportRenderer::SelectionMaskShape::Brush;
        };

        VksplatViewportRenderer::SelectionMaskRequest request{
            .frame_view = frame_view,
            .scene =
                {.model_transforms = &scene_state.model_transforms,
                 .transform_indices = scene_state.transform_indices,
                 .node_visibility_mask = scene_state.node_visibility_mask},
            .shape = map_shape(shape),
            .primitives = primitives,
            .polygon_vertices = polygon_vertices,
            .gut = lfs::rendering::isGutBackend(settings.raster_backend),
            .equirectangular = equirectangular,
            .mip_filter = settings.mip_filter,
            .ring_width = settings.ring_width,
            .picked_ring_id_out = picked_ring_id_out,
            .eligibility_mask = eligibility_mask,
            .view_volume = view_volume,
        };

        const bool force_input_upload =
            (dirty_mask_.load(std::memory_order_relaxed) & DirtyFlag::SPLATS) != 0;
        auto mask = vksplat_viewport_renderer_->buildSelectionMask(
            *last_vulkan_context_, *model, request, force_input_upload);
        if (!mask) {
            return std::unexpected(mask.error());
        }
        try {
            const cudaStream_t consumer_stream = lfs::core::getCurrentCUDAStream();
            mask->sync_to_stream(consumer_stream);
            mask->set_stream(consumer_stream);
        } catch (const std::exception& e) {
            return std::unexpected(std::format(
                "VkSplat selection query stream handoff failed: {}", e.what()));
        }

        ExactRingStatus exact_ring = ExactRingStatus::NotRequested;
        if (shape == VksplatSelectionMaskShape::Ring && picked_ring_id_out) {
            exact_ring = *picked_ring_id_out == std::numeric_limits<std::uint32_t>::max()
                             ? ExactRingStatus::Miss
                             : ExactRingStatus::Hit;
        }
        return SelectionCandidateMask{
            .mask = std::move(*mask),
            .eligibility = eligibility_mask || view_volume
                               ? MaskEligibility::Eligible
                               : MaskEligibility::Unfiltered,
            .exact_ring = exact_ring,
        };
    }

    // Park busy shared-scratch retries (both passive SPLATS refreshes and
    // explicit camera/edit requests) so the GUI thread stays non-blocking and
    // resumes as soon as the 1 ms arena poll sees a ready window.
    void RenderingManager::queueSharedScratchRetry(const DirtyMask retry_dirty) {
        if (retry_dirty == 0) {
            return;
        }
        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->requestArenaHandoff();
        }
        parked_arena_retry_ |= retry_dirty;
    }

    // Park lock-contended training renders without holding an arena handoff so
    // the GUI thread avoids redundant presents and retries once locks drop.
    void RenderingManager::queueLockRetry(const DirtyMask retry_dirty) {
        if (retry_dirty == 0) {
            return;
        }
        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->cancelArenaHandoff();
        }
        parked_lock_retry_ |= retry_dirty;
    }

    void RenderingManager::noteTrainingPreviewDeferred(const DirtyMask frame_dirty) {
        if ((frame_dirty & DirtyFlag::SPLATS) != 0 || has_pending_training_preview_iteration_) {
            training_preview_deferred_ = true;
        }
    }

    void RenderingManager::commitTrainingPreview(const int current_iteration, const bool restart_clock) {
        const int committed_iteration =
            has_pending_training_preview_iteration_
                ? std::max(pending_training_preview_iteration_, current_iteration)
                : current_iteration;
        last_training_preview_iteration_ = committed_iteration;
        has_training_preview_iteration_ = true;
        has_pending_training_preview_iteration_ = false;
        training_preview_deferred_ = false;
        if (restart_clock) {
            frame_lifecycle_service_.restartTrainingRefresh();
        }
    }

    // The configured preview rate is an upper bound; in shared-scratch mode the
    // measured viewer turn stretches the interval (capped at kMaxIdlePreviewIntervalSec)
    // so training keeps kIdlePreviewTrainingShare. Private-scratch previews do
    // not touch the shared arena and ignore stale shared-scratch timings.
    float RenderingManager::trainingRefreshIntervalSec() const {
        bool prefer_private_scratch = false;
        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->harvestCompletedGpuTimings();
            prefer_private_scratch = vksplat_viewport_renderer_->preferPrivateScratchDuringTraining();
        }
        const auto* const arena = lfs::core::GlobalArenaManager::instance().try_get_arena();
        const auto stats = arena ? arena->turn_stats() : lfs::core::RasterizerMemoryArena::TurnStats{};
        const double viewer_turn_ms = stats.viewer_turn_ms + stats.viewer_record_ms;
        const double handoff_wait_ms =
            vksplat_viewport_renderer_ ? vksplat_viewport_renderer_->passiveHandoffWaitMs() : 0.0;
        return computeTrainingRefreshIntervalSec(
            FramerateSettings{}.training_frame_refresh_time_sec,
            viewer_turn_ms,
            handoff_wait_ms,
            prefer_private_scratch);
    }

    void RenderingManager::pollTrainingRefresh(const bool is_training, const int current_iteration) {
        if (!is_training) {
            has_training_preview_iteration_ = false;
            has_pending_training_preview_iteration_ = false;
            training_preview_deferred_ = false;
            if (const DirtyMask training_dirty = frame_lifecycle_service_.handleTrainingRefresh(
                    false, trainingRefreshIntervalSec());
                training_dirty) {
                markDirty(training_dirty, lfs::vis::FrameReason::TrainingPreview);
            }
            return;
        }

        const DirtyMask pending_splats =
            (dirty_mask_.load(std::memory_order_relaxed) | parked_arena_retry_ | parked_lock_retry_) &
            DirtyFlag::SPLATS;
        if (((parked_arena_retry_ | parked_lock_retry_) & DirtyFlag::SPLATS) != 0 ||
            (has_pending_training_preview_iteration_ && pending_splats != 0)) {
            pending_training_preview_iteration_ =
                has_pending_training_preview_iteration_
                    ? std::max(pending_training_preview_iteration_, current_iteration)
                    : current_iteration;
            has_pending_training_preview_iteration_ = true;
            return;
        }

        const DirtyMask training_dirty =
            training_preview_deferred_
                ? DirtyFlag::SPLATS
                : frame_lifecycle_service_.handleTrainingRefresh(true, trainingRefreshIntervalSec());
        if (!training_dirty) {
            return;
        }
        if (has_training_preview_iteration_ &&
            current_iteration <= last_training_preview_iteration_) {
            training_preview_deferred_ = false;
            frame_demand_ledger_.countSkippedPreview();
            return;
        }
        pending_training_preview_iteration_ = current_iteration;
        has_pending_training_preview_iteration_ = true;
        training_preview_deferred_ = false;
        markDirty(training_dirty, lfs::vis::FrameReason::TrainingPreview);
    }

    double RenderingManager::secondsUntilTrainingRefresh() const {
        const DirtyMask pending_splats =
            (dirty_mask_.load(std::memory_order_relaxed) | parked_arena_retry_ | parked_lock_retry_) &
            DirtyFlag::SPLATS;
        if (training_preview_deferred_ && pending_splats == 0) {
            return 0.0;
        }
        return frame_lifecycle_service_.secondsUntilTrainingRefresh(trainingRefreshIntervalSec());
    }

    double RenderingManager::secondsUntilCameraSettle() const {
        if (!camera_settle_pending_) {
            return std::numeric_limits<double>::infinity();
        }
        const auto remaining = camera_settle_deadline_ - std::chrono::steady_clock::now();
        return std::max(0.0, std::chrono::duration<double>(remaining).count());
    }

    void RenderingManager::pollParkedArenaRetry(const SceneManager* const scene_manager) {
        if (parked_arena_retry_ == 0) {
            return;
        }
        if (scene_manager) {
            const auto* const tm = scene_manager->getTrainerManager();
            last_trainer_actively_running_ = tm && tm->isRunning();
        }
        const bool is_explicit_edit = (parked_arena_retry_ & ~DirtyFlag::SPLATS) != 0;
        if (vksplat_viewport_renderer_ &&
            !vksplat_viewport_renderer_->pollOrReserveArenaForRender(
                is_explicit_edit, last_trainer_actively_running_)) {
            return;
        }
        if (const auto* const tm = scene_manager ? scene_manager->getTrainerManager() : nullptr) {
            if (const auto* const trainer = tm->getTrainer()) {
                std::shared_lock<std::shared_mutex> render_probe(
                    trainer->getRenderMutex(), std::try_to_lock);
                if (!render_probe.owns_lock()) {
                    queueLockRetry(std::exchange(parked_arena_retry_, 0));
                    return;
                }
                std::shared_lock<std::shared_mutex> model_probe(
                    trainer->getModelAccessMutex(), std::try_to_lock);
                if (!model_probe.owns_lock()) {
                    // Keep our arena handoff reserved while the optimizer step
                    // finishes so the next step does not race ahead before we render.
                    return;
                }
            }
        }
        dirty_mask_.fetch_or(std::exchange(parked_arena_retry_, 0), std::memory_order_relaxed);
    }

    void RenderingManager::pollParkedLockRetry(const SceneManager* const scene_manager) {
        if (parked_lock_retry_ == 0) {
            return;
        }
        if (const auto* const tm = scene_manager ? scene_manager->getTrainerManager() : nullptr) {
            if (const auto* const trainer = tm->getTrainer()) {
                std::shared_lock<std::shared_mutex> render_probe(
                    trainer->getRenderMutex(), std::try_to_lock);
                if (!render_probe.owns_lock()) {
                    return;
                }
                std::shared_lock<std::shared_mutex> model_probe(
                    trainer->getModelAccessMutex(), std::try_to_lock);
                if (!model_probe.owns_lock()) {
                    return;
                }
            }
        }
        dirty_mask_.fetch_or(std::exchange(parked_lock_retry_, 0), std::memory_order_relaxed);
    }

    void RenderingManager::beginImportRenderCheck(const uint64_t generation) {
        import_render_check_ = true;
        import_render_generation_ = generation;
        import_render_frames_ = 0;
        import_render_result_.reset();
        markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
    }

    bool RenderingManager::importUsesCombinedModel() const {
        std::lock_guard lock(settings_mutex_);
        return !splitViewUsesNodeComparison(settings_.split_view_mode);
    }

    std::optional<std::string> RenderingManager::pollImportRenderCheck(
        const RenderContext& context, const std::function<void()>& prepare_viewport) {
        if (importUsesCombinedModel())
            return prepareImportRenderCheck(context, prepare_viewport);

        // Comparison validation must not leave its provisional pair published. Keep
        // the displayed renderer and capture alive while a private renderer
        // exercises the new pair, then retire that renderer before acknowledgement.
        auto state = std::tie(vksplat_viewport_renderer_, viewport_interop_, viewport_artifact_service_,
                              vulkan_viewport_image_, vulkan_viewport_image_generation_, vulkan_external_viewport_image_,
                              vulkan_external_viewport_image_view_, vulkan_external_viewport_image_layout_,
                              vulkan_external_viewport_image_generation_, vulkan_viewport_image_size_,
                              vulkan_viewport_image_alloc_size_, vulkan_viewport_coordinate_size_, vulkan_viewport_image_flip_y_,
                              split_view_image_generation_, split_left_image_generation_,
                              split_right_image_generation_, split_left_source_, split_left_source_size_, split_left_source_camera_uid_,
                              split_left_source_undistorted_, split_right_source_size_, gt_async_held_display_,
                              vksplat_stale_frame_guard_, parked_arena_retry_, parked_lock_retry_, last_logged_vksplat_render_error_,
                              viewport_projection_generation_, vksplat_idle_since_,
                              camera_settle_pending_, camera_settle_deadline_, navigation_pose_valid_,
                              last_navigation_rotation_, last_navigation_translation_);
        auto saved = std::apply([](auto&... values) { return std::tuple{std::move(values)...}; }, state);
        auto frame = getVulkanMeshFrame();
        const auto info = split_view_service_.getInfo();
        auto restore = [&](void*) {
            clearVulkanMeshFrame();
            viewport_artifact_service_.clearViewportOutput();
            shutdownViewportInterop(context.vulkan_context);
            vksplat_viewport_renderer_.reset(); // Retires submits and releases validation scratch.
            state = std::move(saved);
            setVulkanMeshFrame(std::move(frame));
            FrameResources resources;
            resources.split_view_executed = info.enabled;
            resources.split_info = info;
            split_view_service_.updateInfo(resources);
            cancelImportRenderCheck();
        };
        const std::unique_ptr<void, decltype(restore)> guard(this, restore);
        // Keep the presented images, but do not duplicate the displayed pair's
        // input/scratch allocations while probing a different pair.
        if (auto& displayed_renderer = std::get<0>(saved))
            displayed_renderer->releaseSceneResources();
        viewport_interop_ = std::make_unique<ViewportInteropService>();
        return prepareImportRenderCheck(context, prepare_viewport);
    }

    std::optional<std::string> RenderingManager::prepareImportRenderCheck(
        const RenderContext& context, const std::function<void()>& prepare_viewport) {
        const auto generation = context.scene_manager->getScene().renderGeneration();
        beginImportRenderCheck(generation);
        import_render_preparing_ = true;
        auto viewport = context.viewport;
        // Offscreen submits use the last real viewport extent while minimized;
        // no swapchain acquisition or presentation is needed to allocate slots.
        auto size = last_nonzero_viewport_size_;
        if (size.x <= 0 || size.y <= 0)
            size = glm::max(viewport.frameBufferSize, glm::ivec2{1});
        viewport.frameBufferSize = size;
        viewport.windowSize = size;
        const RenderContext preparation{
            .viewport = viewport,
            .settings = context.settings,
            .scene_manager = context.scene_manager,
            .vulkan_context = context.vulkan_context,
            .preparing_import = true,
            .provisional_import_node = context.provisional_import_node};
        try {
            for (unsigned slot = 0; slot < OutputSlotRing::kFrameRingSize && !import_render_result_; ++slot) {
                markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
                static_cast<void>(renderVulkanFrame(preparation));
            }
        } catch (const std::exception& error) {
            LOG_ERROR("Import render preparation failed: {}", error.what());
            import_render_result_ = error.what();
        }
        import_render_preparing_ = false;
        if (import_render_result_ && import_render_result_->empty() && prepare_viewport)
            prepare_viewport();
        return import_render_result_;
    }

    void RenderingManager::cancelImportRenderCheck() {
        if (import_render_check_)
            markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange); // Publish the prepared scene through the normal viewport pass.
        import_render_check_ = false;
        import_render_result_.reset();
    }

    void RenderingManager::noteImportRenderFrame(const uint64_t generation, std::string error) {
        if (!import_render_preparing_ || !import_render_check_ || import_render_result_ || generation != import_render_generation_)
            return;
        if (!error.empty())
            import_render_result_ = std::move(error);
        // Exercise the normal allocations in every rotating frame slot.
        else if (++import_render_frames_ == OutputSlotRing::kFrameRingSize)
            import_render_result_ = std::string{};
        else
            markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
    }

    void RenderingManager::configureSurfacePicking(FrameContext& frame) const {
        constexpr DirtyMask camera_flags = DirtyFlag::CAMERA | DirtyFlag::OVERLAY;
        const bool camera_only = (frame.frame_dirty & DirtyFlag::CAMERA) &&
                                 !(frame.frame_dirty & ~camera_flags);
        // Camera motion needs color, not a new full-image exact-depth replay.
        // A pending point request marks VIEWPORT and still obtains exact depth.
        frame.exact_surface_picking = exactSurfacePicking() &&
                                      (!camera_only || frame.training_active || frame.deterministic_export ||
                                       splitViewUsesGTComparison(frame.settings.split_view_mode) ||
                                       splitViewUsesNodeComparison(frame.settings.split_view_mode));
    }

    bool RenderingManager::canRenderCachedPointCloudPreview() const {
        if (!point_cloud_vulkan_renderer_ || !point_cloud_vulkan_renderer_->hasCachedGeometry()) {
            return false;
        }
        std::lock_guard lock(settings_mutex_);
        return !split_view_service_.isActive(settings_);
    }

    RenderingManager::VulkanFrameResult RenderingManager::renderCachedPointCloudPreview(
        const RenderContext& context) {
        return renderCachedPointCloudPreviewImpl(context, std::nullopt);
    }

    RenderingManager::VulkanFrameResult RenderingManager::renderCachedPointCloudPreviewImpl(
        const RenderContext& context,
        const std::optional<DirtyMask> explicit_dirty) {
        if (context.offscreen_capture || context.preparing_import || !context.vulkan_context ||
            !point_cloud_vulkan_renderer_ || !point_cloud_vulkan_renderer_->hasCachedGeometry()) {
            return {};
        }

        SceneManager* const scene_manager = context.scene_manager;
        const bool skybox_visible = !scene_manager || scene_manager->learnedSkyboxVisible();
        std::shared_ptr<const std::filesystem::path> environment_map_path;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> learned_skybox;
        RenderSettings frame_settings = [this, skybox_visible, &environment_map_path, &learned_skybox] {
            std::lock_guard lock(settings_mutex_);
            learned_skybox_visible_ = skybox_visible;
            environment_map_path = environment_map_path_;
            learned_skybox = skybox_visible ? learned_skybox_ : nullptr;
            return settings_;
        }();
        if (split_view_service_.isActive(frame_settings)) {
            return {};
        }

        last_vulkan_context_ = context.vulkan_context;
        const auto framebuffer_region =
            resolveFramebufferViewportRegion(context.viewport, context.screen_size_px, context.viewport_region);
        if (framebuffer_region.valid()) {
            framebuffer_viewport_rect_ = {
                .top_left = {framebuffer_region.gl_pos.x,
                             context.viewport.frameBufferSize.y - framebuffer_region.gl_pos.y - framebuffer_region.size.y},
                .size = framebuffer_region.size};
        }
        glm::ivec2 current_size = context.viewport.frameBufferSize;
        if (context.viewport_region) {
            current_size = framebuffer_region.size;
        }
        if (current_size.x <= 0 || current_size.y <= 0) {
            return {.image = vulkan_viewport_image_,
                    .external_image = vulkan_external_viewport_image_,
                    .external_image_view = vulkan_external_viewport_image_view_,
                    .external_image_layout = vulkan_external_viewport_image_layout_,
                    .external_image_generation = vulkan_external_viewport_image_generation_,
                    .image_generation = vulkan_viewport_image_generation_,
                    .size = vulkan_viewport_image_size_,
                    .alloc_size = vulkan_viewport_image_alloc_size_,
                    .flip_y = vulkan_viewport_image_flip_y_};
        }
        last_nonzero_viewport_size_ = current_size;
        initialized_ = true;

        glm::vec2 screen_viewport_pos(0.0f, 0.0f);
        glm::vec2 screen_viewport_size(
            static_cast<float>(context.viewport.windowSize.x),
            static_cast<float>(context.viewport.windowSize.y));
        if (context.viewport_region) {
            screen_viewport_pos = {context.viewport_region->x, context.viewport_region->y};
            screen_viewport_size = {context.viewport_region->width, context.viewport_region->height};
        }
        const auto interaction_panels = buildVulkanInteractionPanels(
            context.viewport,
            split_view_service_,
            frame_settings,
            isSplitWipeActive(),
            screen_viewport_pos,
            screen_viewport_size);
        viewport_interaction_context_.updatePickContext(interaction_panels);

        const auto resize_result = frame_lifecycle_service_.handleViewportResize(current_size);
        if (resize_result.dirty) {
            markDirty(resize_result.dirty, lfs::vis::FrameReason::SceneChange);
        }
        float scale = effectiveSceneRenderScale(frame_settings.render_scale, 1.0f, false);
        if (resize_result.use_interactive_render_scale) {
            scale = std::min(scale, kInteractiveResizeRenderScale);
        }
        if (lfs::core::MemoryPressureCoordinator::instance().pressure_active()) {
            scale = std::clamp(scale * 0.5f, 0.25f, 1.0f);
        }
        const glm::ivec2 render_size(
            std::max(static_cast<int>(std::lround(static_cast<float>(current_size.x) * scale)), 1),
            std::max(static_cast<int>(std::lround(static_cast<float>(current_size.y) * scale)), 1));

        const bool camera_changed = !navigation_pose_valid_ ||
                                    last_navigation_rotation_ != context.viewport.camera.R ||
                                    last_navigation_translation_ != context.viewport.camera.t;
        last_navigation_rotation_ = context.viewport.camera.R;
        last_navigation_translation_ = context.viewport.camera.t;
        navigation_pose_valid_ = true;

        const DirtyMask frame_dirty = explicit_dirty ? *explicit_dirty : dirty_mask_.exchange(0);
        constexpr DirtyMask projection_dirty =
            DirtyFlag::CAMERA | DirtyFlag::SPLATS | DirtyFlag::VIEWPORT | DirtyFlag::SPLIT_VIEW;
        if (camera_changed || (frame_dirty & projection_dirty) != 0) {
            ++viewport_projection_generation_;
            if (viewport_projection_generation_ == 0) {
                ++viewport_projection_generation_;
            }
        }

        const bool has_matching_cached_image =
            vulkan_external_viewport_image_ != VK_NULL_HANDLE &&
            vulkan_viewport_image_size_ == render_size &&
            vulkan_viewport_coordinate_size_ == current_size;
        if (has_matching_cached_image && !camera_changed &&
            (frame_dirty == 0 || frame_dirty == DirtyFlag::OVERLAY)) {
            return {.image = {},
                    .external_image = vulkan_external_viewport_image_,
                    .external_image_view = vulkan_external_viewport_image_view_,
                    .external_image_layout = vulkan_external_viewport_image_layout_,
                    .external_image_generation = vulkan_external_viewport_image_generation_,
                    .image_generation = vulkan_viewport_image_generation_,
                    .size = vulkan_viewport_image_size_,
                    .alloc_size = vulkan_viewport_image_alloc_size_,
                    .flip_y = vulkan_viewport_image_flip_y_,
                    .matches_viewport_extent = true};
        }

        const bool has_learned_skybox = learned_skybox != nullptr;
        SceneRenderState preview_scene_state{};
        if (scene_manager) {
            preview_scene_state.meshes = scene_manager->getScene().getVisibleMeshes(true);
            for (auto& vm : preview_scene_state.meshes) {
                vm.transform = rendering::dataWorldTransformToVisualizerWorld(vm.transform);
                vm.is_selected = scene_manager->selectionState().isNodeSelected(vm.node_id);
            }
        }
        live_ortho_reference_height_.store(context.viewport.windowSize.y, std::memory_order_relaxed);
        live_ortho_scale_overrides_[0].store(
            context.viewport.ortho_scale_override
                ? lfs::rendering::sanitizeOrthoScale(*context.viewport.ortho_scale_override)
                : 0.0f,
            std::memory_order_relaxed);
        const FrameContext frame_ctx{
            .viewport = context.viewport,
            .viewport_region = context.viewport_region,
            .scene_manager = scene_manager,
            .scene_state = std::move(preview_scene_state),
            .settings = frame_settings,
            .render_size = render_size,
            .viewport_pos = {0, 0},
            .ortho_reference_height = context.viewport.windowSize.y,
            .intrinsics_override = context.intrinsics_override,
            .ortho_shear = context.ortho_shear,
            .ortho_focus_distance = context.ortho_focus_distance,
            .frame_dirty = frame_dirty,
            .training_active = true,
            .has_learned_skybox = has_learned_skybox,
            .cursor_preview = {},
            .gizmo = {},
            .view_panels = {}};

        const auto frame = frame_ctx.makeFrameView();
        const glm::mat4 view = frame.getViewMatrix();
        const float near_plane = lfs::rendering::effectiveNearPlane(frame.orthographic, frame.near_plane);
        const glm::mat4 projection = lfs::rendering::createProjectionMatrix(
            frame.size, lfs::rendering::focalLengthToVFov(frame.focal_length_mm), frame.orthographic,
            frame.ortho_scale, near_plane, frame.far_plane);
        glm::mat4 clip_y_flip(1.0f);
        clip_y_flip[1][1] = -1.0f;

        PointCloudVulkanRenderer::RenderRequest vk_req{};
        vk_req.view = view;
        vk_req.view_projection = clip_y_flip * projection * view;
        vk_req.size = frame.size;
        vk_req.pixel_geometry = {
            .storage_size = frame.size,
            .full_raster_size = frame.cameraSize(),
            .storage_origin = frame.subregion_origin,
        };
        vk_req.background_color = frame.background_color;
        vk_req.transparent_background =
            environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox);
        vk_req.orthographic = frame.orthographic;
        vk_req.equirectangular = frame_settings.equirectangular;
        vk_req.ortho_scale = frame.ortho_scale;
        vk_req.focal_y =
            lfs::core::fov2focal(lfs::rendering::focalLengthToVFovRad(frame.focal_length_mm), frame.size.y);
        vk_req.voxel_size = frame_settings.voxel_size;
        vk_req.scaling_modifier = frame_settings.scaling_modifier;
        vk_req.depth_view = frame_settings.depth_view;
        vk_req.depth_view_min = frame_settings.depth_view_min;
        vk_req.depth_view_max = frame_settings.depth_view_max;
        vk_req.depth_visualization_mode = frame_settings.depth_visualization_mode;
        if (const auto& box = cached_point_cloud_filters_.crop) {
            vk_req.crop = PointCloudVulkanRenderer::CropBox{
                .to_local = box->to_local,
                .min = box->min,
                .max = box->max,
                .inverse = box->inverse,
                .desaturate = box->desaturate};
        } else if (const auto& ellipsoid = cached_point_cloud_filters_.crop_ellipsoid) {
            vk_req.crop_ellipsoid = PointCloudVulkanRenderer::CropEllipsoid{
                .to_local = ellipsoid->to_local,
                .radii = ellipsoid->radii,
                .inverse = ellipsoid->inverse,
                .desaturate = ellipsoid->desaturate};
        } else if (cached_point_cloud_filters_.has_crop_polygon &&
                   !cached_point_cloud_filters_.crop_polygon_vertices.empty()) {
            vk_req.crop_polygon = PointCloudVulkanRenderer::CropPolygon{
                .to_local = cached_point_cloud_filters_.crop_polygon_to_local,
                .vertices = cached_point_cloud_filters_.crop_polygon_vertices,
                .half_depth = cached_point_cloud_filters_.crop_polygon_half_depth,
                .inverse = cached_point_cloud_filters_.crop_polygon_inverse,
                .desaturate = cached_point_cloud_filters_.crop_polygon_desaturate};
        }
        if (const auto& volume = cached_point_cloud_filters_.view_volume) {
            vk_req.view_volume = PointCloudVulkanRenderer::ViewVolume{
                .to_local = volume->to_local,
                .min = volume->min,
                .max = volume->max,
                .cull_outside = volume->cull_outside};
        }

        LOG_TIMER("renderVulkanFrame.cached_point_cloud_preview");
        auto render_result = point_cloud_vulkan_renderer_->renderCached(
            *context.vulkan_context, vk_req);
        if (!render_result) {
            LOG_DEBUG("Cached point-cloud preview render skipped: {}", render_result.error().detail());
            return {};
        }

        cached_point_cloud_preview_active_ = true;
        point_cloud_last_frame_serial_ = context.vulkan_context->lastFrameSubmitSerial() + 1;
        vksplat_stale_frame_guard_.onSuccess();
        clearVulkanViewportImageState(render_result->size, render_result->flip_y);
        vulkan_external_viewport_image_ = render_result->image;
        vulkan_external_viewport_image_view_ = render_result->image_view;
        vulkan_external_viewport_image_layout_ = render_result->image_layout;
        vulkan_external_viewport_image_generation_ = render_result->generation;
        vulkan_viewport_coordinate_size_ = current_size;

        if (!frame_ctx.scene_state.meshes.empty() ||
            environmentBackgroundEnabled(frame_settings, has_learned_skybox) ||
            render_result->depth_image_view != VK_NULL_HANDLE) {
            VulkanSplitViewParams empty_split{};
            auto mesh_frame = populateMeshFrame(
                frame_ctx, frame_settings, empty_split, environment_map_path, learned_skybox);
            if (render_result->depth_image_view != VK_NULL_HANDLE) {
                mesh_frame.depth_blit.external_image_view = render_result->depth_image_view;
                mesh_frame.depth_blit.external_image_generation = render_result->depth_generation;
                mesh_frame.depth_blit.depth_is_ndc = true;
                mesh_frame.depth_blit.ndc_to_view_coeffs = {
                    projection[2][2], projection[3][2],
                    projection[2][3], projection[3][3]};
                mesh_frame.depth_blit.flip_y = render_result->flip_y;
                mesh_frame.depth_blit.orthographic = frame.orthographic;
            }
            setVulkanMeshFrame(std::move(mesh_frame));
        } else {
            clearVulkanMeshFrame();
        }
        viewport_interaction_context_.scene_manager = scene_manager;

        return VulkanFrameResult{
            .image = {},
            .external_image = vulkan_external_viewport_image_,
            .external_image_view = vulkan_external_viewport_image_view_,
            .external_image_layout = vulkan_external_viewport_image_layout_,
            .external_image_generation = vulkan_external_viewport_image_generation_,
            .size = vulkan_viewport_image_size_,
            .flip_y = vulkan_viewport_image_flip_y_,
            .matches_viewport_extent = true,
            .rendered = true};
    }

    RenderingManager::VulkanFrameResult RenderingManager::drawVulkanFrame(const RenderContext& context) {
        LOG_TIMER("renderVulkanFrame");
        if (context.deterministic_export && !context.offscreen_capture)
            markDirty(DirtyFlag::ALL, FrameReason::AsyncCompletion, "deterministic_capture");
        if (!context.offscreen_capture && vksplat_stale_frame_guard_.takeRecoveryRequest() && vksplat_viewport_renderer_) {
            // clear_external_backing waits for the arena to be idle. Do this
            // before taking either trainer lock, after the failed frame's borrow
            // publisher has run, so training can finish its active frame. Detach
            // first, outside releaseScratchOnIdle's readback mutex: the arena's
            // shrink callback takes that mutex while holding the arena gate.
            vksplat_viewport_renderer_->cancelArenaHandoff();
            lfs::core::GlobalArenaManager::instance().clear_external_backing();
            vksplat_viewport_renderer_->releaseScratchOnIdle(true);
        }
        SceneManager* const scene_manager = context.scene_manager;
        auto* const trainer_manager = scene_manager ? scene_manager->getTrainerManager() : nullptr;
        if (trainer_manager) {
            if (const auto* trainer = trainer_manager->getTrainer()) {
                bool skybox_changed = false;
                bool mode_changed = false;
                if (auto live_snap = trainer->skybox_snapshot()) {
                    const bool trainer_uses_skybox = trainer->skybox_active();
                    std::lock_guard lock(settings_mutex_);
                    const bool snap_differs =
                        learned_skybox_trainer_ != trainer || !learned_skybox_ ||
                        learned_skybox_->revision != live_snap->revision ||
                        learned_skybox_->degree != live_snap->degree ||
                        learned_skybox_->coeffs != live_snap->coeffs;
                    if (snap_differs) {
                        learned_skybox_ = std::move(live_snap);
                        learned_skybox_trainer_ = trainer;
                        skybox_changed = true;
                    }
                    if (auto_enabled_skybox_trainer_ != trainer && trainer_uses_skybox) {
                        auto_enabled_skybox_trainer_ = trainer;
                        if (settings_.environment_mode == EnvironmentBackgroundMode::SolidColor &&
                            !project_environment_mode_explicit_) {
                            settings_.environment_mode = EnvironmentBackgroundMode::Skysphere;
                            skybox_changed = true;
                            mode_changed = true;
                        }
                    }
                } else {
                    std::lock_guard lock(settings_mutex_);
                    if (learned_skybox_trainer_ != nullptr || learned_skybox_ != nullptr) {
                        learned_skybox_.reset();
                        learned_skybox_trainer_ = nullptr;
                        auto_enabled_skybox_trainer_ = nullptr;
                        skybox_changed = true;
                        if (settings_.environment_mode == EnvironmentBackgroundMode::Skysphere) {
                            settings_.environment_mode = EnvironmentBackgroundMode::SolidColor;
                            mode_changed = true;
                        }
                    }
                }
                if (mode_changed) {
                    markDirty(DirtyFlag::ALL, FrameReason::SettingsChange);
                    auto& generation = app_store().render_settings_generation;
                    generation.set(generation.get() + 1);
                } else if (skybox_changed) {
                    if (trainer_manager->isTrainingActive()) {
                        markDirty(DirtyFlag::SPLATS, FrameReason::TrainingPreview);
                    } else {
                        markDirty(DirtyFlag::SPLATS | DirtyFlag::VIEWPORT, FrameReason::SettingsChange);
                    }
                }
            }
        }
        const bool skybox_visible = !scene_manager || scene_manager->learnedSkyboxVisible();
        std::shared_ptr<const std::filesystem::path> environment_map_path;
        std::shared_ptr<const lfs::core::SkyboxSHSnapshot> learned_skybox;
        RenderSettings frame_settings = [this, &context, skybox_visible, &environment_map_path, &learned_skybox] {
            std::lock_guard lock(settings_mutex_);
            if (!context.offscreen_capture)
                learned_skybox_visible_ = skybox_visible;
            environment_map_path = environment_map_path_;
            learned_skybox = skybox_visible ? learned_skybox_ : nullptr;
            return context.offscreen_capture ? context.settings : settings_;
        }();
        const float offscreen_rasterization_scale = context.offscreen_capture && context.offscreen_reference_height > 0
                                                        ? exportRasterizationScale(context.screen_size_px.y, context.offscreen_reference_height)
                                                        : context.offscreen_render_scale;
        if (context.offscreen_capture)
            frame_settings.mesh_wireframe_width *= offscreen_rasterization_scale;
        const bool has_learned_skybox = learned_skybox != nullptr;
        if (context.preparing_import && splitViewUsesNodeComparison(frame_settings.split_view_mode) && context.scene_manager) {
            const auto nodes = nodeComparisonNodes(context.scene_manager->getScene());
            for (size_t index = 0; index < nodes.size(); ++index) {
                if (nodes[index].node && nodes[index].node->uuid == context.provisional_import_node) {
                    frame_settings.split_view_offset = nodeComparisonImportOffset(nodes.size(), frame_settings.split_view_offset, index);
                    frame_settings.split_view_left_node_id.reset();
                    frame_settings.split_view_right_node_id.reset();
                    LOG_DEBUG("Validating provisional comparison model '{}'", nodes[index].node->name);
                    break;
                }
            }
        }

        const bool is_training = scene_manager && scene_manager->hasDataset() &&
                                 trainer_manager && trainer_manager->isTrainingActive();
        const bool is_training_running = is_training && trainer_manager->isRunning();
        const bool training_initializing = trainer_manager &&
                                           trainer_manager->getState() == TrainingState::Starting;
        const bool trainer_uninitialized_starting =
            training_initializing &&
            trainer_manager &&
            (!trainer_manager->getTrainer() || !trainer_manager->getTrainer()->isInitialized());
        if (trainer_uninitialized_starting && !context.offscreen_capture && !context.preparing_import &&
            !split_view_service_.isActive(frame_settings) &&
            point_cloud_vulkan_renderer_ && point_cloud_vulkan_renderer_->hasCachedGeometry()) {
            if (auto preview = renderCachedPointCloudPreviewImpl(context, std::nullopt);
                preview.rendered || preview.external_image != VK_NULL_HANDLE) {
                return preview;
            }
        }
        if (std::exchange(cached_point_cloud_preview_active_, false)) {
            dirty_mask_.fetch_or(DirtyFlag::ALL, std::memory_order_relaxed);
        }
        if (!is_training && vksplat_viewport_renderer_) {
            // Clear a callback capturing the previous trainer before any cached or
            // minimized-frame early return can leave it reachable by an auxiliary submit.
            vksplat_viewport_renderer_->setLiveSubmitCallback({});
            vksplat_viewport_renderer_->cancelArenaHandoff();
        }
        if (context.vulkan_context) {
            last_vulkan_context_ = context.vulkan_context;
        }
        if (!is_training && vksplat_viewport_renderer_ &&
            vksplat_terminal_release_pending_.exchange(false, std::memory_order_acq_rel)) {
            // TrainingCompleted is posted by the training side, but Vulkan
            // resources must be released on this render thread. The event is
            // emitted only after the trainer's B3 cleanup has detached its
            // arena backing, so this also drops the viewer's final import.
            vksplat_viewport_renderer_->releaseScratchOnIdle(true);
            vksplat_idle_since_ = {};
        }

        const auto framebuffer_region =
            resolveFramebufferViewportRegion(context.viewport, context.screen_size_px, context.viewport_region);
        if (framebuffer_region.valid() && !context.preparing_import && !context.offscreen_capture) {
            // resolveFramebufferViewportRegion reports a GL bottom-left origin; window
            // readbacks are top-left, so store the flipped form callers actually crop with.
            framebuffer_viewport_rect_ = {
                .top_left = {framebuffer_region.gl_pos.x,
                             context.viewport.frameBufferSize.y - framebuffer_region.gl_pos.y - framebuffer_region.size.y},
                .size = framebuffer_region.size};
        }
        glm::ivec2 current_size = context.viewport.frameBufferSize;
        if (context.viewport_region) {
            current_size = framebuffer_region.size;
        }
        // Minimized / zero-extent: no presentable viewport work. Never hold a
        // resize training pause, never start model reads, and never publish
        // new viewer borrows — the trainer continues headless on the existing
        // handshake fences only. Restore re-enters the normal frame path.
        if (current_size.x <= 0 || current_size.y <= 0) {
            if (vksplat_viewport_renderer_) {
                vksplat_viewport_renderer_->setLiveSubmitCallback({});
                vksplat_viewport_renderer_->cancelArenaHandoff();
            }
            releaseResizeTrainingPause();
            return {.image = vulkan_viewport_image_,
                    .size = vulkan_viewport_image_size_,
                    .flip_y = vulkan_viewport_image_flip_y_};
        }
        if (!context.preparing_import && !context.offscreen_capture)
            last_nonzero_viewport_size_ = current_size;
        initialized_ = true;

        std::optional<lfs::core::CUDAStreamGuard> frame_stream_guard;
        const auto cached_frame_result = [this, current_size](const bool deferred = false) -> VulkanFrameResult {
            if (!vksplat_stale_frame_guard_.canUseCachedFrame()) {
                return {.deferred = deferred};
            }
            if (vulkan_external_viewport_image_ != VK_NULL_HANDLE) {
                return {.image = {},
                        .external_image = vulkan_external_viewport_image_,
                        .external_image_view = vulkan_external_viewport_image_view_,
                        .external_image_layout = vulkan_external_viewport_image_layout_,
                        .external_image_generation = vulkan_external_viewport_image_generation_,
                        .image_generation = vulkan_viewport_image_generation_,
                        .size = vulkan_viewport_image_size_,
                        .alloc_size = vulkan_viewport_image_alloc_size_,
                        .flip_y = vulkan_viewport_image_flip_y_,
                        .matches_viewport_extent =
                            vulkan_viewport_coordinate_size_ == current_size,
                        .deferred = deferred};
            }
            if (!vulkan_viewport_image_) {
                return {.image = {},
                        .image_generation = split_view_image_generation_,
                        .size = vulkan_viewport_image_size_,
                        .alloc_size = vulkan_viewport_image_alloc_size_,
                        .flip_y = vulkan_viewport_image_flip_y_,
                        .matches_viewport_extent =
                            vulkan_viewport_coordinate_size_ == current_size,
                        .deferred = deferred};
            }
            return {.image = vulkan_viewport_image_,
                    .image_generation = vulkan_viewport_image_generation_,
                    .size = vulkan_viewport_image_size_,
                    .alloc_size = vulkan_viewport_image_alloc_size_,
                    .flip_y = vulkan_viewport_image_flip_y_,
                    .matches_viewport_extent =
                        vulkan_viewport_coordinate_size_ == current_size,
                    .deferred = deferred};
        };
        const auto defer_shared_scratch = [this](const std::string& reason) {
            if (reason.find("arena is busy") != std::string::npos) {
                // No standing reservation: the retry on the next frame waits
                // for its window actively (waitForArenaHandoff) and a parked
                // preview polls. Reserving here held training out for the
                // whole GUI round trip after every failed attempt.
                (void)vksplat_stale_frame_guard_.onDeferral(
                    StaleFrameGuard::DeferralKind::ArenaContention);
                return;
            }
            if (vksplat_stale_frame_guard_.onDeferral()) {
                LOG_WARN("VkSplat shared scratch deferred {} viewport attempts; dropping stale viewport and resetting scratch before the next attempt: {}",
                         StaleFrameGuard::kMaxCachedDeferrals, reason);
                // Reset alone still needs arena access on the next render.
                // Hide the old publication until fresh output is available;
                // the renderer retains its output allocations and GPU fences.
                clearVulkanViewportImageState();
                clearVulkanMeshFrame();
                viewport_artifact_service_.clearViewportOutput();
            }
        };
        const auto update_cached_split_position = [this, &frame_settings](const bool require_position_change) -> bool {
            if (!split_view_service_.isActive(frame_settings)) {
                return false;
            }

            const float split_position = std::clamp(frame_settings.split_position, 0.0f, 1.0f);
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            if (!vulkan_mesh_frame_.split_view.enabled) {
                return false;
            }

            auto& split = vulkan_mesh_frame_.split_view;
            // A cached two-camera image cannot be reused on the first wipe frame.
            if (isSplitWipeActive() && split.left.normalize_x_to_panel)
                return false;
            // Comparison panels are rendered with a 12.5%-viewport-width overlap around
            // the cached splitter. A drag inside that overlap only changes the
            // composite divider; leaving it is the point where panel renders must
            // be refreshed at the new widths/origins.
            if (splitViewUsesNodeComparison(frame_settings.split_view_mode) &&
                (split_position < split.right.start_position ||
                 split_position > split.left.end_position)) {
                return false;
            }
            const bool split_position_changed =
                split.split_position != split_position ||
                split.left.end_position != split_position ||
                split.right.start_position != split_position ||
                (vulkan_mesh_frame_.panels.size() == 2 &&
                 (vulkan_mesh_frame_.panels[0].end_position != split_position ||
                  vulkan_mesh_frame_.panels[1].start_position != split_position));
            if (!split_position_changed) {
                return !require_position_change;
            }

            split.split_position = split_position;
            if (!splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                split.left.start_position = 0.0f;
                split.left.end_position = split_position;
                split.right.start_position = split_position;
                split.right.end_position = 1.0f;
            }

            if (vulkan_mesh_frame_.panels.size() == 2) {
                vulkan_mesh_frame_.panels[0].start_position = 0.0f;
                vulkan_mesh_frame_.panels[0].end_position = split_position;
                vulkan_mesh_frame_.panels[1].start_position = split_position;
                vulkan_mesh_frame_.panels[1].end_position = 1.0f;
            }
            viewport_artifact_service_.invalidateCapturedImage();
            return true;
        };
        const auto has_cached_split_view_output = [this]() -> bool {
            if (vulkan_viewport_image_size_.x <= 0 || vulkan_viewport_image_size_.y <= 0) {
                return false;
            }
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            return vulkan_mesh_frame_.split_view.enabled;
        };

        const auto ensure_auxiliary_rendering_engine =
            [this]() -> std::expected<lfs::rendering::RenderingEngine*, std::string> {
            if (!engine_) {
                engine_ = lfs::rendering::RenderingEngine::create();
            }
            if (!engine_->isInitialized()) {
                if (auto init_result = engine_->initialize(); !init_result) {
                    return std::unexpected(init_result.error());
                }
            }
            return engine_.get();
        };

        glm::vec2 screen_viewport_pos(0.0f, 0.0f);
        glm::vec2 screen_viewport_size(
            static_cast<float>(context.viewport.windowSize.x),
            static_cast<float>(context.viewport.windowSize.y));
        if (context.viewport_region) {
            screen_viewport_pos = {context.viewport_region->x, context.viewport_region->y};
            screen_viewport_size = {context.viewport_region->width, context.viewport_region->height};
        }
        const auto interaction_panels = buildVulkanInteractionPanels(
            context.viewport,
            split_view_service_,
            frame_settings,
            isSplitWipeActive(),
            screen_viewport_pos,
            screen_viewport_size);
        if (!context.preparing_import && !context.offscreen_capture)
            viewport_interaction_context_.updatePickContext(interaction_panels);

        const auto resize_result = context.offscreen_capture
                                       ? ViewportFrameLifecycleService::ResizeResult{}
                                       : frame_lifecycle_service_.handleViewportResize(current_size);
        if (resize_result.dirty) {
            markDirty(resize_result.dirty, lfs::vis::FrameReason::SceneChange);
        }
        const bool resize_deferring = !context.preparing_import && !context.offscreen_capture &&
                                      frame_lifecycle_service_.isResizeDeferring();
        const auto requested_upscaler = sceneUpscalerBackendFromId(frame_settings.scene_upscaler)
                                            .value_or(SceneUpscalerBackend::Native);
        const auto reported_upscaler = sceneUpscalerRuntimeSelection();
        const bool spatial_runtime_ready =
            reported_upscaler.requested == requested_upscaler &&
            reported_upscaler.effective == SceneUpscalerBackend::Spatial &&
            !reported_upscaler.fellBack();
        float scale = effectiveSceneRenderScale(
            frame_settings.render_scale,
            frame_settings.scene_upscaler_scale,
            spatial_runtime_ready);
        if (!context.preparing_import && resize_result.use_interactive_render_scale) {
            scale = std::min(scale, kInteractiveResizeRenderScale);
        }
        // Only unresolved viewer allocation failures lease a reduced preview.
        // Training allocation retries must not lower the viewer resolution.
        if (lfs::core::MemoryPressureCoordinator::instance().pressure_active()) {
            scale = std::clamp(scale * 0.5f, 0.25f, 1.0f);
        }
        if (context.offscreen_capture)
            scale = 1.0f;
        glm::ivec2 render_size(
            std::max(static_cast<int>(std::lround(static_cast<float>(current_size.x) * scale)), 1),
            std::max(static_cast<int>(std::lround(static_cast<float>(current_size.y) * scale)), 1));
        // Ground-truth comparison is a stable reference readout. Its preview
        // resolution follows only the viewport size and the base render scale;
        // scene reconstruction, interactive-resize, and memory-pressure
        // reductions must not re-size it, otherwise toggling the reconstruction
        // setting re-decodes the reference image and briefly flashes a stale
        // cache entry (possibly from a different camera).
        const float gt_comparison_scale =
            effectiveSceneRenderScale(frame_settings.render_scale, 1.0f, false);
        const glm::ivec2 gt_comparison_size =
            detail::gtComparisonOutputSize(current_size, frame_settings.render_scale);
        auto& resolution_profiler = lfs::diagnostics::VramProfiler::instance();
        resolution_profiler.setGauge("viewer.resolution.scene.base_scale",
                                     effectiveSceneRenderScale(frame_settings.render_scale, 1.0f, false));
        resolution_profiler.setGauge(
            "viewer.resolution.scene.reconstruction_scale",
            !spatial_runtime_ready
                ? 1.0
                : frame_settings.scene_upscaler_scale);
        resolution_profiler.setGauge("viewer.resolution.scene.effective_scale", scale);
        const DirtyMask pending_dirty = dirty_mask_.load(std::memory_order_relaxed);
        const bool only_split_position_pending =
            (pending_dirty & ~DirtyFlag::SPLIT_POSITION) == 0;
        const bool split_position_requires_panel_rerender =
            split_view_service_.isIndependentDualActive(frame_settings) && !isSplitWipeActive();
        // Import validation must execute panel allocations, not reuse the
        // splitter's cached image while other dirty work remains deferred.
        if (!context.preparing_import && (pending_dirty & DirtyFlag::SPLIT_POSITION) != 0 &&
            !split_position_requires_panel_rerender &&
            vulkan_viewport_image_size_ == render_size &&
            has_cached_split_view_output() &&
            update_cached_split_position(!only_split_position_pending)) {
            dirty_mask_.fetch_and(~DirtyFlag::SPLIT_POSITION, std::memory_order_relaxed);
            LOG_PERF("renderVulkanFrame: split-position early cache HIT (returning cached image)");
            return cached_frame_result();
        }

        // Window resize/minimize must never alter the training schedule. Viewer
        // work quiesces itself (cached frames while deferring; output-ring
        // recreate waits ring watermarks only). pauseTrainingTemporary is not
        // used on this path — other interactive wait sites keep it.

        const auto now = std::chrono::steady_clock::now();
        const bool camera_changed = !navigation_pose_valid_ ||
                                    last_navigation_rotation_ != context.viewport.camera.R ||
                                    last_navigation_translation_ != context.viewport.camera.t;
        last_navigation_rotation_ = context.viewport.camera.R;
        last_navigation_translation_ = context.viewport.camera.t;
        navigation_pose_valid_ = true;
        if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->harvestCompletedGpuTimings();
        }
        const bool prefer_private_training_scratch =
            is_training && !context.offscreen_capture &&
            vksplat_viewport_renderer_ &&
            vksplat_viewport_renderer_->preferPrivateScratchDuringTraining();
        auto* arena = lfs::core::GlobalArenaManager::instance().try_get_arena();
        const double viewer_turn_ms = arena ? arena->turn_stats().viewer_turn_ms : 0.0;
        const bool rest_only =
            is_training_running && !prefer_private_training_scratch &&
            navigationRendersOnlyAtRest(viewer_turn_ms);
        if (rest_only && camera_changed) {
            camera_settle_pending_ = true;
            camera_settle_deadline_ = now + kCameraSettle;
        }
        if (rest_only && camera_settle_pending_ && now < camera_settle_deadline_ &&
            (vulkan_external_viewport_image_ != VK_NULL_HANDLE || vulkan_viewport_image_)) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                LOG_WARN("Viewport GPU rendering takes {:.0f} ms median (interactive budget {:.0f} ms): "
                         "deferring navigation previews until the camera rests",
                         viewer_turn_ms, kInteractiveViewerBudgetMs);
            }
            if (arena)
                arena->cancel_viewer_prediction();
            // Retain CAMERA until the settle wakeup; never reserve scratch while
            // deferring. New input, rather than this retry, extends the deadline.
            noteTrainingPreviewDeferred(dirty_mask_.load(std::memory_order_relaxed));
            dirty_mask_.fetch_or(DirtyFlag::CAMERA, std::memory_order_relaxed);
            if (vksplat_viewport_renderer_)
                vksplat_viewport_renderer_->cancelArenaHandoff();
            return cached_frame_result(true);
        }
        camera_settle_pending_ = false;
        if (prefer_private_training_scratch &&
            scene_manager && scene_manager->getTrainerManager() &&
            scene_manager->getTrainerManager()->isRunning() &&
            (vulkan_external_viewport_image_ != VK_NULL_HANDLE || vulkan_viewport_image_)) {
            const DirtyMask current_dirty = dirty_mask_.load(std::memory_order_relaxed);
            constexpr DirtyMask kNavOnlyMask = DirtyFlag::CAMERA | DirtyFlag::SPLATS | DirtyFlag::OVERLAY;
            if ((current_dirty & DirtyFlag::CAMERA) != 0 &&
                (current_dirty & ~kNavOnlyMask) == 0 &&
                last_private_nav_render_time_ != std::chrono::steady_clock::time_point{} &&
                now - last_private_nav_render_time_ < std::chrono::milliseconds(15)) {
                noteTrainingPreviewDeferred(current_dirty);
                return cached_frame_result(true);
            }
        }
        if (arena) {
            const DirtyMask effective_dirty =
                dirty_mask_.load(std::memory_order_relaxed) | parked_arena_retry_ | parked_lock_retry_;
            if (is_training_running && !prefer_private_training_scratch &&
                (effective_dirty & DirtyFlag::CAMERA) != 0)
                arena->prepare_viewer_frame();
            else
                arena->cancel_viewer_prediction();
        }

        // Training previews never wait for a step-boundary read, including
        // discrete layout resizes. On contention, retain the previous matching
        // frame and retry on the next cadence tick; the GUI commits a staged
        // layout only after matches_viewport_extent reports a fresh output.
        // This also applies without a cached frame: model growth can hold the
        // exclusive lock while waiting for chunk binding on this viewer thread.
        const bool training_try_lock = is_training;
        auto render_lock = acquireLiveModelRenderLock(scene_manager, training_try_lock);
        const bool render_lock_contended = training_try_lock && !render_lock.has_value() &&
                                           scene_manager && scene_manager->getTrainerManager() &&
                                           scene_manager->getTrainerManager()->getTrainer();

        const lfs::core::SplatData* model = nullptr;
        SceneRenderState scene_state;
        size_t comparison_identity = 0;
        bool has_comparison_point_cloud = false;
        auto sample_model_under_lock = [&]() {
            scene_state = {};
            comparison_identity = 0;
            has_comparison_point_cloud = false;
            if (!scene_manager) {
                model = nullptr;
                return;
            }
            LOG_TIMER("renderVulkanFrame.buildRenderState");
            if (splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                // Comparison draws owned node models. Do not concatenate them
                // into a hidden combined copy just to fill FrameContext.model.
                scene_manager->getScene().discardUnconsolidatedModelCache();
                scene_state = scene_manager->buildRenderState({.metadata_only = true});
                model = nullptr;
                const auto pair = resolveNodeComparisonPair(
                    scene_manager->getScene(),
                    frame_settings.split_view_offset,
                    frame_settings.split_view_left_node_id,
                    frame_settings.split_view_right_node_id);
                if (pair) {
                    const auto* const left_node = pair->left.node;
                    const auto* const right_node = pair->right.node;
                    comparison_identity =
                        reinterpret_cast<size_t>(left_node) ^
                        (reinterpret_cast<size_t>(right_node) << 1);
                    if (left_node && left_node->model) {
                        comparison_identity ^=
                            reinterpret_cast<size_t>(left_node->model.get());
                    }
                    if (right_node && right_node->model) {
                        comparison_identity ^=
                            reinterpret_cast<size_t>(right_node->model.get());
                    }
                    if (left_node && left_node->point_cloud)
                        comparison_identity ^= reinterpret_cast<size_t>(left_node->point_cloud.get());
                    if (right_node && right_node->point_cloud)
                        comparison_identity ^= reinterpret_cast<size_t>(right_node->point_cloud.get());
                    has_comparison_point_cloud =
                        (left_node && left_node->point_cloud && left_node->point_cloud->size() > 0) ||
                        (right_node && right_node->point_cloud && right_node->point_cloud->size() > 0);
                    return;
                }
                // Invalid comparison settings must still yield a normal, populated
                // scene snapshot for the full-view fallback (including a lone cloud).
            }
            model = scene_manager->getModelForRendering();
            scene_state = scene_manager->buildRenderState();
        };
        if (!render_lock_contended) {
            sample_model_under_lock();
            releaseLodLeafRenderViewUnlessFor(model);
        }
        bool has_renderable_model = false;
        bool has_visible_gaussian_model = false;
        bool has_point_cloud = false;
        bool has_meshes = false;
        bool has_environment = false;
        bool has_render_content = false;
        auto refresh_content_flags = [&]() {
            has_renderable_model = hasRenderableGaussians(model);
            has_visible_gaussian_model =
                has_renderable_model && scene_state.visible_splat_count > 0;
            if (!has_visible_gaussian_model &&
                splitViewUsesNodeComparison(frame_settings.split_view_mode) && scene_manager) {
                if (const auto pair = resolveNodeComparisonPair(
                        scene_manager->getScene(),
                        frame_settings.split_view_offset,
                        frame_settings.split_view_left_node_id,
                        frame_settings.split_view_right_node_id)) {
                    const auto has_splat = [](const NodeComparisonNode& entry) {
                        return entry.node && entry.node->type == core::NodeType::SPLAT &&
                               (hasRenderableGaussians(entry.node->model.get()) || entry.splat_slot.has_value());
                    };
                    has_visible_gaussian_model = has_splat(pair->left) || has_splat(pair->right);
                }
                if (!has_visible_gaussian_model) {
                    has_visible_gaussian_model = hasRenderableGaussians(
                        scene_manager->getScene().peekCombinedModel());
                }
                has_renderable_model = has_visible_gaussian_model;
            }
            has_point_cloud =
                scene_state.point_cloud != nullptr && scene_state.point_cloud->size() > 0;
            has_meshes = std::any_of(scene_state.meshes.begin(),
                                     scene_state.meshes.end(),
                                     [](const auto& mesh) { return mesh.mesh || mesh.collision; });
            has_environment = environmentBackgroundEnabled(frame_settings, has_learned_skybox);
            has_render_content =
                has_visible_gaussian_model || has_point_cloud || has_comparison_point_cloud || has_meshes || has_environment;
        };
        refresh_content_flags();
        if (context.offscreen_capture && !has_visible_gaussian_model && has_point_cloud)
            return {.offscreen_unsupported = true};
        const size_t model_ptr = comparison_identity != 0 ? comparison_identity
                                                          : reinterpret_cast<size_t>(model);
        // Edit-mode handoff moves the same SplatData into a scene node. Its
        // address does not change, but the trainer's GPU handshake is gone.
        // Use dataset ownership, not Running/Paused, so completion alone does
        // not reset the renderer while the trainer still owns its fences.
        const auto model_source = scene_manager && scene_manager->hasDataset()
                                      ? ViewportFrameLifecycleService::ModelSource::Training
                                      : ViewportFrameLifecycleService::ModelSource::Scene;

        // Skip model-change tracking while the step-boundary lock is contended:
        // model_ptr is null only because densify holds exclusive, not because the
        // scene dropped the model. Treating it as a change would wipe the retained
        // last splat image (the whole point of the cadence path).
        if (!render_lock_contended && !context.offscreen_capture) {
            if (const auto model_change = frame_lifecycle_service_.handleModelChange(model_ptr, viewport_artifact_service_, model_source);
                model_change.changed) {
                invalidateGTComparisonImageCache();
                clearVulkanViewportImageState();
                // The mesh frame borrows a depth view from the same renderer output ring.
                clearVulkanMeshFrame();
                last_logged_vksplat_render_error_.clear();
                // The device cache survives model changes and owns no scene resources.
                if (vksplat_viewport_renderer_ && !vksplat_viewport_renderer_->prewarmOnly()) {
                    if (is_training && lfs::rendering::isVkSplatBackend(frame_settings.raster_backend)) {
                        LOG_DEBUG("Preserving VkSplat renderer across training model change");
                    } else {
                        // The trainer must drop the fence handle before reset destroys
                        // the CUDA import it points at.
                        if (trainer_manager) {
                            if (auto* trainer = trainer_manager->getTrainer()) {
                                trainer->setViewerReleaseFence(nullptr);
                            }
                        }
                        // reset() destroys render_stream_; drop it from the TLS current
                        // stream first so the rest of the frame doesn't enqueue work on a
                        // stale handle. Re-installed after the handshake re-init below.
                        frame_stream_guard.reset();
                        // A deferred frame may present the GUI without binding a new image.
                        unbindViewportSceneImage();
                        vksplat_viewport_renderer_->reset();
                        // Clear GT async ticket host state after ring teardown.
                        gt_async_depth_ticket_ = 0;
                        gt_async_refresh_pending_ = false;
                        gt_async_depth_dest_ = {};
                        gt_async_ticket_mode_ = GTComparisonMode::RGB;
                        gt_async_ticket_intrinsics_.reset();
                        gt_async_ticket_flip_y_ = false;
                        gt_async_ticket_metadata_ = {};
                        gt_async_held_display_.reset();
                        gt_async_held_flip_y_ = false;
                        gt_async_held_metadata_ = {};
                    }
                }
                viewport_artifact_service_.clearViewportOutput();
                markDirty(DirtyFlag::ALL, lfs::vis::FrameReason::SceneChange);
            }
        } // !render_lock_contended model-change tracking

        const bool synchronize_vksplat_input_upload = is_training;

        const bool has_cached_gpu_only_frame = [&]() {
            if (vulkan_viewport_image_size_.x <= 0 || vulkan_viewport_image_size_.y <= 0) {
                return false;
            }
            std::lock_guard lock(vulkan_mesh_frame_mutex_);
            return vulkan_mesh_frame_.split_view.enabled ||
                   !vulkan_mesh_frame_.items.empty() ||
                   vulkan_mesh_frame_.environment.enabled;
        }();
        const bool has_cached_viewport_output =
            vulkan_viewport_image_ != nullptr ||
            vulkan_external_viewport_image_ != VK_NULL_HANDLE ||
            has_cached_gpu_only_frame;
        LOG_PERF("renderVulkanFrame.resize deferring={} render={} interactive_scale={} completed={} render_scale={:.2f} render_size={}x{} current_size={}x{}",
                 resize_deferring,
                 resize_result.render_resized_frame,
                 resize_result.use_interactive_render_scale,
                 resize_result.completed,
                 scale,
                 render_size.x,
                 render_size.y,
                 current_size.x,
                 current_size.y);

        if (const DirtyMask required_dirty = frame_lifecycle_service_.requiredDirtyMask(
                has_cached_viewport_output,
                has_render_content,
                frame_settings.split_view_mode);
            required_dirty) {
            dirty_mask_.fetch_or(required_dirty, std::memory_order_relaxed);
        }

        DirtyMask frame_dirty = context.offscreen_capture ? DirtyFlag::ALL : dirty_mask_.exchange(0);
        if (vksplat_viewport_renderer_ && !context.offscreen_capture) {
            vksplat_viewport_renderer_->invalidateStochasticHistory(frame_dirty);
            vksplat_viewport_renderer_->setCameraNavigating(
                is_training_running && ((frame_dirty | parked_arena_retry_ | parked_lock_retry_) & DirtyFlag::CAMERA) != 0);
        }
        if (lod_controller_ && lod_controller_->hasReadyResults()) {
            frame_dirty |= DirtyFlag::CAMERA;
        }
        if (lod_controller_ && lod_controller_->transitionActive()) {
            frame_dirty |= DirtyFlag::CAMERA;
        }
        constexpr DirtyMask projection_dirty =
            DirtyFlag::CAMERA | DirtyFlag::SPLATS | DirtyFlag::VIEWPORT | DirtyFlag::SPLIT_VIEW;
        if (!context.offscreen_capture && (frame_dirty & projection_dirty) != 0) {
            ++viewport_projection_generation_;
            if (viewport_projection_generation_ == 0) {
                ++viewport_projection_generation_;
            }
        }
        LOG_PERF("renderVulkanFrame.frame_dirty=0x{:x} model={} pc={} mesh={} env={} lock_contended={}",
                 frame_dirty,
                 has_renderable_model,
                 has_point_cloud,
                 has_meshes,
                 has_environment,
                 render_lock_contended);
        // On contention, retain any previous output and park a lightweight lock
        // retry (releasing any arena handoff so the trainer finishes cleanly).
        if (render_lock_contended) {
            noteTrainingPreviewDeferred(frame_dirty);
            if (frame_dirty != 0) {
                queueLockRetry(vksplatSharedScratchRetryDirty(frame_dirty));
            } else if (vksplat_viewport_renderer_) {
                vksplat_viewport_renderer_->cancelArenaHandoff();
            }
            if (training_initializing && !context.offscreen_capture && !context.preparing_import &&
                !split_view_service_.isActive(frame_settings) &&
                point_cloud_vulkan_renderer_ && point_cloud_vulkan_renderer_->hasCachedGeometry()) {
                render_lock.reset();
                if (auto preview = renderCachedPointCloudPreviewImpl(context, frame_dirty);
                    preview.rendered) {
                    return preview;
                }
            }
            LOG_PERF("renderVulkanFrame: {} lock contended (deferring preview)",
                     training_initializing ? "training initialization" : "step-boundary");
            render_lock.reset();
            return cached_frame_result(true);
        }
        // Scene state is authoritative here (contended frames returned above): nothing
        // visible must clear the viewport even when a cached frame exists — a consolidated
        // multi-splat scene keeps the same combined-model pointer when every node is
        // hidden, so model-change tracking never clears the stale image.
        if (!has_render_content) {
            if (context.offscreen_capture)
                return {};
            if (!export_draw_)
                clearSelectionIsolationView();
            if (scene_manager)
                noteImportRenderFrame(scene_manager->getScene().renderGeneration());
            clearVulkanViewportImageState();
            vulkan_viewport_coordinate_size_ = current_size;
            last_logged_vksplat_render_error_.clear();
            viewport_artifact_service_.clearViewportOutput();
            clearVulkanMeshFrame();
            render_lock.reset();
            return {.matches_viewport_extent = true, .rendered = true};
        }

        const DirtyMask split_deferred_dirty = frame_dirty & ~DirtyFlag::SPLIT_POSITION;
        if (!context.preparing_import && (frame_dirty & DirtyFlag::SPLIT_POSITION) != 0 &&
            !split_position_requires_panel_rerender &&
            has_cached_viewport_output &&
            update_cached_split_position(split_deferred_dirty != 0)) {
            const DirtyMask deferred_dirty = split_deferred_dirty;
            if (deferred_dirty != 0) {
                dirty_mask_.fetch_or(deferred_dirty, std::memory_order_relaxed);
            }
            LOG_PERF("renderVulkanFrame: split-position cache HIT (returning cached image, deferred_dirty=0x{:x})",
                     deferred_dirty);
            render_lock.reset();
            return cached_frame_result();
        }

        constexpr DirtyMask kResizeDeferBlockedDirty =
            DirtyFlag::CAMERA | DirtyFlag::SELECTION | DirtyFlag::SPLATS |
            DirtyFlag::MESH | DirtyFlag::PPISP | DirtyFlag::BACKGROUND |
            DirtyFlag::SPLIT_VIEW;
        if (resize_deferring &&
            has_cached_viewport_output &&
            !resize_result.render_resized_frame &&
            (frame_dirty & kResizeDeferBlockedDirty) == 0) {
            if (!splitViewUsesIndependentPanels(frame_settings.split_view_mode)) {
                update_cached_split_position(false);
            }
            constexpr DirtyMask resize_defer_consumed_dirty =
                DirtyFlag::VIEWPORT | DirtyFlag::OVERLAY;
            const DirtyMask deferred_dirty = frame_dirty & ~resize_defer_consumed_dirty;
            if (deferred_dirty != 0) {
                dirty_mask_.fetch_or(deferred_dirty, std::memory_order_relaxed);
            }
            LOG_PERF("renderVulkanFrame: resize defer (returning cached image)");
            render_lock.reset();
            return cached_frame_result();
        }

        const bool vksplat_viewport_resize =
            is_training &&
            context.vulkan_context != nullptr &&
            vksplat_viewport_renderer_ != nullptr &&
            vksplat_viewport_renderer_->nextOutputImagesNeedResize(
                render_size,
                VksplatViewportRenderer::OutputSlot::Main) &&
            lfs::rendering::isVkSplatBackend(frame_settings.raster_backend);
        if (vksplat_viewport_resize) {
            // While the viewport size is moving, return cached frames without
            // starting model reads or publishing viewer borrows. Once it is
            // stable, ensureOutputImages retires prior rings through the
            // producer/consumer watermarks; the viewport-independent exportable
            // model import is retained. A normal live submit then re-arms the
            // handshake.
            if (!resize_result.require_immediate_output_resize &&
                has_cached_viewport_output &&
                frame_lifecycle_service_.resizeRecentlyChanged(kTrainingOutputResizeStableDelay)) {
                noteTrainingPreviewDeferred(frame_dirty);
                dirty_mask_.fetch_or(vksplatOutputResizeRetryDirty(frame_dirty),
                                     std::memory_order_relaxed);
                if (vksplat_viewport_renderer_) {
                    vksplat_viewport_renderer_->setLiveSubmitCallback({});
                }
                render_lock.reset();
                return cached_frame_result(true);
            }
            // Drain in-flight viewer CUDA work before output-ring recreate so
            // the trainer's waitForModelReaders has at most one residual frame.
            if (vksplat_viewport_renderer_ && vksplat_viewport_renderer_->renderStream()) {
                const cudaError_t drain =
                    cudaStreamSynchronize(vksplat_viewport_renderer_->renderStream());
                if (drain != cudaSuccess) {
                    LOG_WARN("Viewer resize quiesce: render-stream sync failed: {} ({})",
                             cudaGetErrorName(drain),
                             cudaGetErrorString(drain));
                }
            }
            LOG_DEBUG("VkSplat output resize to {}x{} (viewer-side quiesce; training continues)",
                      render_size.x,
                      render_size.y);
        }

        // Camera thumbnails are uploaded and composited by the GUI viewport
        // pass. Reuse the cached splat image for an overlay-only refresh; a
        // thumbnail must never turn a stream-in update into a full splat pass.
        const bool gt_readback_pending =
            gt_async_depth_ticket_ != 0 &&
            splitViewUsesGTComparison(frame_settings.split_view_mode) &&
            !gtComparisonUsesRGBReference(frame_settings.gt_comparison_mode);
        if (!vksplat_viewport_resize && !gt_readback_pending &&
            (frame_dirty == 0 || frame_dirty == DirtyFlag::OVERLAY) &&
            has_cached_viewport_output) {
            LOG_PERF("renderVulkanFrame: cache HIT (returning cached image)");
            render_lock.reset();
            return cached_frame_result();
        }

        // Only a frame that will perform renderer work may join the trainer's
        // read epoch. Cached frames must not enqueue a legacy-stream wait or
        // publish a reader edge that serializes the next training step.
        if (is_training && context.vulkan_context &&
            lfs::rendering::isVkSplatBackend(frame_settings.raster_backend)) {
            if (!vksplat_viewport_renderer_) {
                vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
            }
            if (const auto ok = vksplat_viewport_renderer_->ensureHandshakeReady(*context.vulkan_context); !ok) {
                LOG_WARN("VkSplat handshake pre-init skipped: {}", ok.error());
            }
        }
        // ensureHandshakeReady() may recreate render_stream_. Install the current
        // stream before any frame preparation can enqueue CUDA work.
        frame_stream_guard.reset();
        if (vksplat_viewport_renderer_ && vksplat_viewport_renderer_->renderStream()) {
            frame_stream_guard.emplace(vksplat_viewport_renderer_->renderStream());
        }
        lfs::training::Trainer* live_trainer = nullptr;
        if (is_training && trainer_manager && vksplat_viewport_renderer_ &&
            vksplat_viewport_renderer_->renderStream() &&
            vksplat_viewport_renderer_->renderCompleteFence()) {
            // A live stream without its release fence is a partial initialization;
            // render() will fail too, so never install a handshake missing the
            // trainer's reverse dependency.
            live_trainer = trainer_manager->getTrainer();
        }
        // Held shared until all CPU/GPU frame preparation and readback paths exit.
        // Always try_to_lock during live training so a mid-step optimizer
        // exclusive never stalls the UI thread. Check model_access_mutex_ BEFORE
        // reserving shared scratch so a busy optimizer lock never bounces an
        // arena handoff without rendering.
        const bool prefer_private_for_lock =
            is_training && !context.offscreen_capture &&
            vksplat_viewport_renderer_ &&
            vksplat_viewport_renderer_->preferPrivateScratchDuringTraining();
        std::optional<std::shared_lock<std::shared_mutex>> model_read_lock;
        if (live_trainer) {
            std::shared_lock<std::shared_mutex> candidate(
                live_trainer->getModelAccessMutex(), std::try_to_lock);
            if (!candidate.owns_lock()) {
                noteTrainingPreviewDeferred(frame_dirty);
                if (frame_dirty != 0) {
                    if (is_training && !prefer_private_for_lock && vksplat_viewport_renderer_) {
                        queueSharedScratchRetry(vksplatSharedScratchRetryDirty(frame_dirty));
                    } else {
                        queueLockRetry(vksplatSharedScratchRetryDirty(frame_dirty));
                    }
                }
                LOG_PERF("renderVulkanFrame: model-access lock contended (non-blocking defer, has_cache={})",
                         has_cached_viewport_output);
                render_lock.reset();
                return has_cached_viewport_output ? cached_frame_result(true) : VulkanFrameResult{.deferred = true};
            }
            model_read_lock.emplace(std::move(candidate));
        }
        if (is_training && context.vulkan_context &&
            lfs::rendering::isVkSplatBackend(frame_settings.raster_backend)) {
            // Non-blocking shared-scratch admission preflight BEFORE entering
            // the model-read epoch or preparing inputs. Restricted to Gaussian
            // VkSplat paths so point-cloud mode never reserves training scratch.
            const bool trainer_actively_running = trainer_manager && trainer_manager->isRunning();
            last_trainer_actively_running_ = trainer_actively_running;
            if (!context.offscreen_capture && !frame_settings.point_cloud_mode &&
                has_visible_gaussian_model && !prefer_private_for_lock) {
                const bool is_explicit_edit = (frame_dirty & ~DirtyFlag::SPLATS) != 0;
                if (!vksplat_viewport_renderer_->pollOrReserveArenaForRender(
                        is_explicit_edit, trainer_actively_running)) {
                    noteTrainingPreviewDeferred(frame_dirty);
                    const DirtyMask retry_dirty = vksplatSharedScratchRetryDirty(frame_dirty);
                    queueSharedScratchRetry(retry_dirty);
                    LOG_PERF("renderVulkanFrame: shared scratch busy (non-blocking park, retry_dirty=0x{:x})",
                             retry_dirty);
                    model_read_lock.reset();
                    render_lock.reset();
                    return has_cached_viewport_output ? cached_frame_result(true) : VulkanFrameResult{.deferred = true};
                }
            }
        }
        if (live_trainer && prefer_private_for_lock && (frame_dirty & DirtyFlag::CAMERA) != 0) {
            last_private_nav_render_time_ = now;
        }
        const auto commit_rendered_training_preview = [this, &context, is_training, trainer_manager, frame_dirty]() {
            if (context.offscreen_capture || !is_training) {
                return;
            }
            const int current_iter = trainer_manager ? trainer_manager->getCurrentIteration() : 0;
            const bool restart_clock =
                training_preview_deferred_ || (frame_dirty & ~DirtyFlag::SPLATS) != 0;
            commitTrainingPreview(current_iter, restart_clock);
        };
        std::optional<std::uint64_t> live_revision;
        if (live_trainer) {
            live_trainer->setViewerReleaseFence(vksplat_viewport_renderer_->renderCompleteFence());
            live_revision = live_trainer->beginModelRead(vksplat_viewport_renderer_->renderStream());
            lfs::training::Trainer* const trainer = live_trainer;
            vksplat_viewport_renderer_->setLiveSubmitCallback(
                [trainer](const std::uint64_t value) { trainer->publishViewerBorrow(value); });
        } else if (vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_->setLiveSubmitCallback({});
        }
        // Prompt callbacks publish after each submit. This scope-exit edge also
        // covers preparation errors after CUDA model reads but before a submit.
        struct ViewerBorrowPublisher {
            lfs::training::Trainer* trainer;
            VksplatViewportRenderer* renderer;
            ~ViewerBorrowPublisher() {
                if (trainer && renderer) {
                    try {
                        trainer->endModelRead(renderer->renderStream());
                        trainer->publishViewerBorrow(renderer->renderCompleteValue());
                    } catch (const std::exception& e) {
                        LOG_ERROR("ViewerBorrowPublisher: endModelRead/publishViewerBorrow failed "
                                  "during frame teardown: {}",
                                  e.what());
                    } catch (...) {
                        LOG_ERROR("ViewerBorrowPublisher: endModelRead/publishViewerBorrow failed "
                                  "during frame teardown with an unknown error");
                    }
                }
            }
        } viewer_borrow_publisher{live_trainer, vksplat_viewport_renderer_.get()};

        auto capture_seconds = scene_manager ? scene_manager->getScene().temporalCameraFrame() : std::nullopt;
        if (live_trainer) {
            if (const double seconds = live_trainer->activeTemporalSeconds(); seconds >= 0.0)
                capture_seconds = seconds;
        }
        auto* preview_trainer = live_trainer;
        std::optional<std::shared_lock<std::shared_mutex>> preview_read_lock;
        // Declared after preview_read_lock so endModelRead() always records its CUDA completion
        // event BEFORE preview_read_lock unlocks model_access_mutex_.
        struct StoppedPreviewReadGuard {
            lfs::training::Trainer* trainer = nullptr;
            cudaStream_t stream = nullptr;
            StoppedPreviewReadGuard() = default;
            StoppedPreviewReadGuard(const StoppedPreviewReadGuard&) = delete;
            StoppedPreviewReadGuard& operator=(const StoppedPreviewReadGuard&) = delete;
            ~StoppedPreviewReadGuard() {
                if (trainer) {
                    try {
                        trainer->endModelRead(stream);
                    } catch (const std::exception& e) {
                        LOG_ERROR("StoppedPreviewReadGuard: endModelRead failed: {}", e.what());
                    } catch (...) {
                        LOG_ERROR("StoppedPreviewReadGuard: endModelRead failed with unknown error");
                    }
                }
            }
        } stopped_preview_read_guard;
        bool preview_lock_contended = false;
        if (!is_training && trainer_manager) {
            preview_trainer = trainer_manager->getTrainer();
            if (preview_trainer && preview_trainer->isInitialized()) {
                std::shared_lock<std::shared_mutex> candidate(
                    preview_trainer->getModelAccessMutex(), std::try_to_lock);
                if (candidate.owns_lock()) {
                    preview_read_lock.emplace(std::move(candidate));
                    const cudaStream_t preview_stream =
                        (vksplat_viewport_renderer_ && vksplat_viewport_renderer_->renderStream())
                            ? vksplat_viewport_renderer_->renderStream()
                            : lfs::core::getCurrentCUDAStream();
                    (void)preview_trainer->beginModelRead(preview_stream);
                    stopped_preview_read_guard.trainer = preview_trainer;
                    stopped_preview_read_guard.stream = preview_stream;
                } else {
                    if (frame_settings.apply_appearance_correction && preview_trainer->hasPPISP()) {
                        if (frame_dirty != 0)
                            queueLockRetry(vksplatSharedScratchRetryDirty(frame_dirty));
                        render_lock.reset();
                        return has_cached_viewport_output ? cached_frame_result(true)
                                                          : VulkanFrameResult{.deferred = true};
                    }
                    preview_lock_contended = true;
                    preview_trainer = nullptr;
                }
            }
        }
        auto* temporal = preview_trainer && preview_trainer->isInitialized() && model && capture_seconds &&
                                 scene_manager->getScene().getTrainingModel() == model
                             ? dynamic_cast<lfs::training::ITemporalTrainingStrategy*>(&preview_trainer->get_strategy_mutable())
                             : nullptr;
        auto* motion = temporal ? temporal->temporal_motion() : nullptr;
        if (preview_lock_contended && temporal_source_ == model && temporal_sample_) {
            model = temporal_sample_.get();
            scene_state.combined_model = model;
            scene_state.owned_combined_model = temporal_sample_;
        } else if (motion && vksplat_viewport_renderer_) {
            const auto generation = scene_manager->getScene().renderGeneration();
            const auto effective_revision =
                live_revision
                    ? live_revision
                    : std::optional<std::uint64_t>{static_cast<std::uint64_t>(preview_trainer->get_current_iteration())};
            // Camera redraws within one trainer revision (including post-training orbit)
            // reuse the deformed pose without reallocating GPU buffers.
            const bool reuse = effective_revision && temporal_sample_live_revision_ == effective_revision &&
                               temporal_source_ == model && temporal_source_generation_ == generation &&
                               temporal_sample_seconds_ == capture_seconds && (frame_dirty & DirtyFlag::SPLATS) == 0;
            auto sampled = reuse ? temporal_sample_ : nullptr;
            if (!sampled) {
                auto pose = motion->preview_pose(*model, *capture_seconds, vksplat_viewport_renderer_->renderStream(),
                                                 makeViewerSplatTensorAllocator());
                sampled = std::make_shared<const core::SplatData>(
                    model->render_pose(std::move(pose.means), std::move(pose.rotations), std::move(pose.logits)));
                ++temporal_sample_revision_;
            }
            temporal_source_ = model;
            temporal_source_generation_ = generation;
            temporal_motion_slots_.clear();
            temporal_motion_gpu_ = {};
            temporal_sample_ = sampled;
            temporal_sample_seconds_ = capture_seconds;
            temporal_sample_live_revision_ = effective_revision;
            model = sampled.get();
            scene_state.combined_model = model;
            scene_state.owned_combined_model = std::move(sampled);
        } else if (!scene_manager || !model || is_training || !temporal_splat_seconds_) {
            temporal_source_ = nullptr;
            temporal_motion_slots_.clear();
            temporal_motion_gpu_ = {};
            temporal_sample_.reset();
            temporal_sample_seconds_.reset();
            temporal_sample_live_revision_.reset();
        } else {
            applyTemporalPoseToSceneState(scene_manager, scene_state);
            model = scene_state.combined_model;
        }

        const bool isolated = scene_manager && !export_draw_ &&
                              applySelectionIsolation(*scene_manager, scene_state,
                                                      frame_settings.isolate_selected_gaussians,
                                                      frame_settings.split_view_mode);
        if (isolated)
            model = scene_state.combined_model;
        const auto isolation_revision = isolated ? model->deleted_mask_version() : 0;

        // Explicit panel models are rendered without scene-wide meshes or effects.
        if (independent_panel_overrides_) {
            scene_state.meshes.clear();
        } else {
            scene_state.reveal = sequencer_reveal_;
            if (scene_manager)
                attachCustomEffect(scene_state, *scene_manager, scene_time_);
        }
        // Stored orthographic scales refer to the on-screen viewport height. An export
        // frame names the height its scale was measured at.
        const int ortho_reference_height =
            context.offscreen_capture && context.offscreen_reference_height > 0
                ? context.offscreen_reference_height
                : context.viewport.windowSize.y;
        if (!context.offscreen_capture) {
            live_ortho_reference_height_.store(context.viewport.windowSize.y, std::memory_order_relaxed);
            live_ortho_scale_overrides_[0].store(
                context.viewport.ortho_scale_override
                    ? lfs::rendering::sanitizeOrthoScale(*context.viewport.ortho_scale_override)
                    : 0.0f,
                std::memory_order_relaxed);
            const auto& secondary_viewport = split_view_service_.secondaryViewport();
            live_ortho_scale_overrides_[1].store(
                secondary_viewport.ortho_scale_override
                    ? lfs::rendering::sanitizeOrthoScale(*secondary_viewport.ortho_scale_override)
                    : 0.0f,
                std::memory_order_relaxed);
        }
        FrameContext frame_ctx{
            .viewport = context.viewport,
            .viewport_region = context.viewport_region,
            .render_lock_held = render_lock.has_value(),
            .scene_manager = scene_manager,
            .model = model,
            .scene_state = std::move(scene_state),
            .settings = frame_settings,
            .render_size = render_size,
            .viewport_pos = {0, 0},
            .ortho_reference_height = ortho_reference_height,
            .intrinsics_override = context.intrinsics_override,
            .ortho_shear = context.ortho_shear,
            .ortho_focus_distance = context.ortho_focus_distance,
            .frame_dirty = frame_dirty,
            .training_active = is_training,
            .has_learned_skybox = has_learned_skybox,
            .deterministic_export = context.deterministic_export,
            .gaussian_selection_visible = gaussian_selection_visible_,
            .cursor_preview = viewport_overlay_service_.cursorPreview(),
            .gizmo = viewport_overlay_service_.makeFrameGizmoState(),
            .hovered_camera_id = camera_interaction_service_.hoveredCameraId(),
            .current_camera_id = camera_interaction_service_.currentCameraId(),
            .current_camera_view_index = camera_interaction_service_.currentCameraViewIndex(),
            .hovered_gaussian_id = viewport_overlay_service_.hoveredGaussianId(),
            .view_panels = {}};
        configureSurfacePicking(frame_ctx);

        // Resolve every visible family's inputs before choosing the frame's immutable publication.
        if (!context.offscreen_capture && shader_service_ && shader_service_->hasBindings() && (frame_ctx.scene_state.custom_effect || shader_service_->hasApplicableBindings(sequencer_custom_reveal_)) && (model || (scene_manager && splitViewUsesNodeComparison(frame_settings.split_view_mode))) && context.vulkan_context && !frame_settings.point_cloud_mode) {
            auto base = buildViewportRenderRequest(frame_ctx, render_size);
            struct PlannedModel {
                const core::SplatData* model = nullptr;
                const core::SceneNode* comparison_node = nullptr;
                int visible_index = -1;
            };
            std::vector<PlannedModel> models;
            if (model) {
                models.push_back({.model = model});
            }
            if (scene_manager && splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                models.clear();
                if (const auto pair = resolveNodeComparisonPair(
                        scene_manager->getScene(),
                        frame_settings.split_view_offset,
                        frame_settings.split_view_left_node_id,
                        frame_settings.split_view_right_node_id)) {
                    // As the panels draw: each side's own model, else the combined model for both.
                    const auto owned = [](const NodeComparisonNode& entry) { return entry.node && hasRenderableGaussians(entry.node->model.get()) ? entry.node->model.get() : nullptr; };
                    const std::array sides{pair->left, pair->right};
                    const bool own = std::ranges::all_of(sides, [&](const auto& entry) { return !entry.splat_slot || owned(entry); });
                    for (const auto& entry : sides) {
                        const auto* const panel = own ? owned(entry) : scene_manager->getScene().peekCombinedModel();
                        if (!entry.node || entry.node->type != core::NodeType::SPLAT ||
                            entry.node->point_cloud || entry.node->point_cloud_source ||
                            !hasRenderableGaussians(panel)) {
                            continue;
                        }
                        const auto* const scoped_node = own ? entry.node : nullptr;
                        const int visible_index = (own && entry.splat_slot) ? static_cast<int>(*entry.splat_slot) : -1;
                        const bool already_planned = std::ranges::any_of(models, [&](const PlannedModel& existing) {
                            return existing.model == panel && existing.comparison_node == scoped_node;
                        });
                        if (!already_planned) {
                            models.push_back({.model = panel,
                                              .comparison_node = scoped_node,
                                              .visible_index = visible_index});
                        }
                    }
                }
            }
            std::vector<std::string> hosts;
            for (const auto& planned_entry : models) {
                const auto* const planned_model = planned_entry.model;
                auto request = base;
                request.gut = rendering::isGutBackend(rendering::normalizeViewerRasterBackend(request.raster_backend, request.gut));
                if (planned_entry.comparison_node && scene_manager) {
                    applyNodeComparisonNodeScope(
                        request.scene,
                        request.filters,
                        request.overlay,
                        frame_ctx,
                        *planned_entry.comparison_node,
                        planned_entry.visible_index);
                    scopeCustomEffectToSlot(request.custom_effect, planned_entry.visible_index);
                }
                // Traversal can select its cut later in this frame. Preparation only needs
                // the storage kind, so admit its LoD storage before the cut is available.
                const std::uint32_t first_leaf = 0;
                if (planned_model == model && model->lod_tree && model->lod_tree->has_tree()) {
                    request.lod_indices = &first_leaf;
                    request.lod_count = 1;
                }
                const auto planned = vksplat_viewport_renderer_->prepare(
                    *context.vulkan_context, *planned_model, request,
                    VksplatViewportRenderer::OutputSlot::Main, synchronize_vksplat_input_upload);
                if (!planned)
                    continue; // admission failures defer the frame; no discovery draw is submitted here
                auto inputs = planned->inputs;
                const auto add = [&](const auto& decision) {
                    const auto host = vksplat_viewport_renderer_->hostsFor(decision).host;
                    if (!host.empty() && !std::ranges::contains(hosts, host))
                        hosts.emplace_back(host);
                };
                add(inputs);
                if (splitViewUsesGTComparison(frame_settings.split_view_mode) && !gtComparisonUsesRGBReference(frame_settings.gt_comparison_mode))
                    add(vksplat_viewport_renderer_->prepareDecision(request, VksplatViewportRenderer::OutputSlot::Preview, synchronize_vksplat_input_upload, true).inputs);
                // The first panel can finish warmup before the second panel submits.
                if (planned->warmup) {
                    inputs.survivors = true;
                    add(inputs);
                }
            }
            custom_hosts_planned_ = hosts;
            shader_service_->demandLive(hosts, last_complete_);
            syncCustomPrograms();
            frame_ctx.scene_state.custom_effect.reset();
            if (scene_manager)
                attachCustomEffect(frame_ctx.scene_state, *scene_manager, scene_time_);
        }

        if (!context.offscreen_capture && shader_service_ && shader_service_->hasBindings() && (frame_settings.point_cloud_mode || (!frame_ctx.scene_state.custom_effect && !shader_service_->hasApplicableBindings(sequencer_custom_reveal_))))
            shader_service_->demandLive({}, last_complete_);

        std::shared_ptr<lfs::core::Tensor> rendered_image;
        lfs::rendering::FrameMetadata rendered_metadata{};
        std::string render_error;
        bool rendered_image_contains_ground_truth = false;
        std::optional<GTComparisonGuideCamera> rendered_gt_camera;
        std::optional<SplitViewInfo> rendered_split_info;
        VulkanSplitViewParams pending_split_view{};
        // Mesh shown on each node-comparison side; null where that side is not a mesh.
        std::array<const lfs::core::MeshData*, 2> node_comparison_meshes{};
        const auto release_inactive_split_outputs = [&] {
            if (vksplat_viewport_renderer_ && !split_view_service_.isActive(frame_settings)) {
                vksplat_viewport_renderer_->releaseSplitOutputResources();
            }
        };

        const auto populate_split_mesh_panels =
            [&](VulkanMeshFrame& frame) {
                if (frame.items.empty() || !pending_split_view.enabled) {
                    return;
                }
                if (splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                    // Each side draws only its own mesh through the full-viewport camera.
                    lfs::vis::VulkanMeshViewportPanel panel{
                        .view_projection = frame.view_projection,
                        .camera_position = frame.camera_position,
                        .camera_backward = frame.camera_backward,
                        .full_viewport_projection = true,
                        .orthographic = frame.orthographic};
                    if (frame_settings.equirectangular) {
                        const auto view = frame_ctx.makeViewportData();
                        panel.view = view.getViewMatrix();
                        panel.projection = view.getProjectionMatrix();
                        panel.equirectangular = true;
                    }
                    const float split_position = std::clamp(frame_settings.split_position, 0.0f, 1.0f);
                    frame.panels = {panel, panel};
                    frame.panels[0].end_position = split_position;
                    frame.panels[1].start_position = split_position;
                    for (auto& item : frame.items) {
                        item.panel_mask = (item.mesh == node_comparison_meshes[0] ? 1u : 0u) |
                                          (item.mesh == node_comparison_meshes[1] ? 2u : 0u);
                    }
                    return;
                }
                if (!splitViewUsesIndependentPanels(frame_settings.split_view_mode)) {
                    return;
                }
                const auto layouts = split_view_service_.panelLayouts(frame_settings, render_size.x);
                if (!layouts || render_size.y <= 0) {
                    return;
                }
                const bool wipe = isSplitWipeActive();
                frame.panels.clear();
                const auto append_panel =
                    [&](const Viewport& viewport, const std::size_t index) {
                        const auto& layout = (*layouts)[index];
                        const glm::ivec2 panel_size =
                            wipe ? render_size : glm::ivec2{std::max(layout.width, 1), render_size.y};
                        const auto panel_view = frame_ctx.makeViewportData(viewport, panel_size);
                        lfs::vis::VulkanMeshViewportPanel panel{
                            .start_position = layout.start_position,
                            .end_position = layout.end_position,
                            .view_projection = panel_view.getProjectionMatrix() * panel_view.getViewMatrix(),
                            .camera_position = panel_view.translation,
                            .camera_backward = panel_view.rotation[2],
                            .full_viewport_projection = wipe,
                            .orthographic = panel_view.orthographic};
                        if (frame_settings.equirectangular) {
                            panel.view = panel_view.getViewMatrix();
                            panel.projection = panel_view.getProjectionMatrix();
                            panel.equirectangular = true;
                        }
                        frame.panels.push_back(panel);
                    };
                append_panel(context.viewport, 0);
                append_panel(wipe ? context.viewport : split_view_service_.secondaryViewport(), 1);
            };

        struct RenderedPanel {
            std::shared_ptr<lfs::core::Tensor> image;
            lfs::rendering::FrameMetadata metadata;
            VkImageView external_image_view = VK_NULL_HANDLE;
            std::uint64_t external_image_generation = 0;
            lfs::vis::VulkanDepthBlitParams depth_blit{};
            bool flip_y = false;
            glm::ivec2 size{0, 0};
            glm::ivec2 alloc_size{0, 0};
        };

        const auto ensure_cuda_viewport_image =
            [](std::shared_ptr<lfs::core::Tensor> image,
               const std::string_view label) -> std::shared_ptr<lfs::core::Tensor> {
            if (!image || !image->is_valid()) {
                return {};
            }
            if (image->device() == lfs::core::Device::CUDA) {
                return image;
            }
            auto cuda_image = image->cuda();
            if (!cuda_image.is_valid() || cuda_image.device() != lfs::core::Device::CUDA) {
                LOG_WARN("{} produced a non-CUDA tensor; falling back to the external image path", label);
                return {};
            }
            return std::make_shared<lfs::core::Tensor>(std::move(cuda_image));
        };
        const auto ensure_cuda_gt_viewport_image =
            [this](std::shared_ptr<lfs::core::Tensor> image,
                   const int camera_uid,
                   const glm::ivec2 size,
                   const bool undistorted,
                   const std::string_view label) -> std::shared_ptr<lfs::core::Tensor> {
            if (!image || !image->is_valid()) {
                return {};
            }
            if (image->device() == lfs::core::Device::CPU &&
                (image.get() != split_left_source_ || size != split_left_source_size_ ||
                 camera_uid != split_left_source_camera_uid_ ||
                 undistorted != split_left_source_undistorted_)) {
                split_left_source_ = image.get();
                split_left_source_size_ = size;
                split_left_source_camera_uid_ = camera_uid;
                split_left_source_undistorted_ = undistorted;
                // High bit keeps this counter disjoint from the per-frame
                // split_view_image_generation_ space so slot-side comparisons
                // can never collide across the two counters.
                split_left_image_generation_ =
                    (split_left_image_generation_ + 1) | SPLIT_LEFT_GENERATION_BIT;
            }
            if (image->device() == lfs::core::Device::CUDA) {
                return image;
            }
            if (gt_comparison_cuda_image_ && gt_comparison_cuda_source_ == image.get() &&
                gt_comparison_cuda_generation_ == split_left_image_generation_ &&
                gt_comparison_cuda_camera_uid_ == camera_uid && gt_comparison_cuda_size_ == size &&
                gt_comparison_cuda_undistorted_ == undistorted) {
                return gt_comparison_cuda_image_;
            }
            auto cuda_image = image->cuda();
            if (!cuda_image.is_valid() || cuda_image.device() != lfs::core::Device::CUDA) {
                LOG_WARN("{} produced a non-CUDA tensor; falling back to the external image path", label);
                return {};
            }
            gt_comparison_cuda_source_ = image.get();
            gt_comparison_cuda_generation_ = split_left_image_generation_;
            gt_comparison_cuda_camera_uid_ = camera_uid;
            gt_comparison_cuda_size_ = size;
            gt_comparison_cuda_undistorted_ = undistorted;
            gt_comparison_cuda_image_ =
                std::make_shared<lfs::core::Tensor>(std::move(cuda_image));
            return gt_comparison_cuda_image_;
        };

        VkSemaphore latest_vksplat_completion_semaphore = VK_NULL_HANDLE;
        std::uint64_t latest_vksplat_completion_value = 0;
        bool vksplat_inputs_forced_this_frame = false;
        const auto note_lod_page_generation = [&](const std::uint64_t generation) {
            if (generation == 0 || generation == lod_controller_page_map_generation_) {
                return;
            }
            LOG_DEBUG("LOD page map generation advanced: renderer={} controller={}",
                      generation,
                      lod_controller_page_map_generation_);
            notifyAsyncLodResultsReady();
        };
        const auto note_vksplat_render_progress =
            [&](const VksplatViewportRenderer::RenderResult& result) {
                if (!export_draw_) {
                    custom_frame_drawing_ |= result.custom_active;
                    custom_frame_complete_ &= !result.custom_pending;
                }
                if (result.lod_streaming_active) {
                    requestRenderFollowUp();
                }
                if (result.stochastic_accumulation_active) {
                    markDirty(DirtyFlag::CAMERA, FrameReason::StochasticAccumulation);
                }
            };
        // Meshes draw over this panel after composition.
        const auto mesh_background_panel = [&]() -> RenderedPanel {
            const bool transparent =
                environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox);
            const glm::vec4 color =
                transparent ? glm::vec4(0.0f, 0.0f, 0.0f, 0.0f)
                            : glm::vec4(frame_settings.background_color, 1.0f);
            if (!mesh_only_split_background_ ||
                glm::any(glm::notEqual(mesh_only_split_background_color_, color))) {
                auto image = lfs::core::Tensor::from_vector(
                    {color.r, color.g, color.b, color.a}, {4, 1, 1}, lfs::core::Device::CPU);
                mesh_only_split_background_ =
                    std::make_shared<lfs::core::Tensor>(std::move(image));
                mesh_only_split_background_color_ = color;
            }
            lfs::rendering::FrameMetadata metadata{};
            metadata.valid = true;
            return RenderedPanel{.image = mesh_only_split_background_,
                                 .metadata = std::move(metadata),
                                 .size = {1, 1},
                                 .alloc_size = {1, 1}};
        };
        const auto render_panel_image =
            [&](const Viewport& source_viewport,
                const glm::ivec2 panel_size,
                const std::optional<SplitViewPanelId> panel_id,
                const std::optional<std::vector<bool>>& node_visibility_override,
                const lfs::core::SplatData* model_override = nullptr,
                const std::vector<glm::mat4>* model_transforms_override = nullptr,
                const std::optional<VksplatViewportRenderer::OutputSlot> vksplat_output_slot = std::nullopt,
                const lfs::rendering::ViewportRenderRequest* request_override = nullptr,
                const bool force_point_cloud = false,
                const NodeComparisonNode* comparison_node = nullptr)
            -> std::expected<RenderedPanel, std::string> {
            const lfs::core::SplatData* const panel_model = model_override ? model_override : model;
            const bool panel_has_visible_gaussian_model =
                hasRenderableGaussians(panel_model) &&
                (model_override != nullptr || panel_model != model || has_visible_gaussian_model);
            if (panel_size.x <= 0 || panel_size.y <= 0) {
                return std::unexpected("Invalid split-view panel size");
            }

            if ((frame_settings.point_cloud_mode || !panel_has_visible_gaussian_model) && has_point_cloud && !panel_model) {
                const bool use_multi_pc = frame_ctx.scene_state.point_cloud_model_transforms.size() > 1;
                const std::vector<glm::mat4> single_pc_transforms = {frame_ctx.scene_state.point_cloud_transform};
                const auto& point_cloud_transforms = use_multi_pc
                                                         ? frame_ctx.scene_state.point_cloud_model_transforms
                                                         : single_pc_transforms;
                const auto state = buildSplitViewPointCloudPanelRenderState(frame_ctx, panel_size, &source_viewport);
                lfs::rendering::PointCloudRenderRequest request{
                    .frame_view = state.frame_view,
                    .render = state.render,
                    .scene =
                        {.model_transforms = &point_cloud_transforms,
                         .transform_indices = use_multi_pc ? frame_ctx.scene_state.point_cloud_transform_indices : nullptr,
                         .node_visibility_mask = use_multi_pc ? frame_ctx.scene_state.point_cloud_visibility_mask
                                                              : std::vector<bool>{}},
                    .filters = state.filters,
                    .overlay = state.overlay,
                    .transparent_background =
                        environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox)};
                auto auxiliary_engine = ensure_auxiliary_rendering_engine();
                if (!auxiliary_engine) {
                    return std::unexpected(auxiliary_engine.error());
                }
                auto result = (*auxiliary_engine)->renderPointCloudImage(*frame_ctx.scene_state.point_cloud, request);
                if (!result || !result->image) {
                    return std::unexpected(result ? "Raw point-cloud panel render returned no image"
                                                  : result.error());
                }
                const bool flip_y = result->metadata.flip_y;
                return RenderedPanel{.image = std::move(result->image),
                                     .metadata = std::move(result->metadata),
                                     .flip_y = flip_y};
            }

            if (!panel_has_visible_gaussian_model) {
                if (splitViewUsesIndependentPanels(frame_settings.split_view_mode) &&
                    !frame_ctx.scene_state.meshes.empty()) {
                    return mesh_background_panel();
                }
                return std::unexpected("No renderable model for split-view panel");
            }

            if (frame_settings.point_cloud_mode || force_point_cloud) {
                auto state = buildSplitViewPointCloudPanelRenderState(frame_ctx, panel_size, &source_viewport);
                if (frame_settings.split_view_mode == SplitViewMode::NodeComparison && panel_id) {
                    // Clip like the Gaussian panels: the camera spans the whole viewport.
                    const auto layouts = makeNodeComparisonPanelLayouts(render_size.x, frame_settings.split_position);
                    state.frame_view.subregion_origin = {layouts[splitViewPanelIndex(*panel_id)].panel.x, 0};
                    state.frame_view.subregion_full_size = render_size;
                }
                std::vector<glm::mat4> transforms_storage;
                auto scene = state.scene;
                if (model_transforms_override) {
                    if (model_override && !node_visibility_override) {
                        scene = {};
                    }
                    scene.model_transforms = model_transforms_override;
                } else if (!scene.model_transforms) {
                    transforms_storage = {glm::mat4(1.0f)};
                    scene.model_transforms = &transforms_storage;
                }
                if (node_visibility_override) {
                    scene.node_visibility_mask = *node_visibility_override;
                }
                lfs::rendering::PointCloudRenderRequest request{
                    .frame_view = state.frame_view,
                    .render = state.render,
                    .scene = scene,
                    .filters = state.filters,
                    .overlay = state.overlay,
                    .transparent_background =
                        environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox)};
                if (comparison_node && comparison_node->node && scene_manager &&
                    splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                    // Each panel draws one owned model. Scope selection,
                    // brush preview and crop filters to that same node.
                    auto scoped = buildPointCloudNodeRenderRequest(
                        frame_ctx, scene_manager->getScene(), *comparison_node->node, panel_size,
                        *request.scene.model_transforms);
                    request.filters = std::move(scoped.filters);
                    request.overlay = std::move(scoped.overlay);
                }
                auto auxiliary_engine = ensure_auxiliary_rendering_engine();
                if (!auxiliary_engine) {
                    return std::unexpected(auxiliary_engine.error());
                }
                auto result = (*auxiliary_engine)->renderPointCloudImage(*panel_model, request);
                if (!result || !result->image) {
                    return std::unexpected(result ? "Point-cloud panel render returned no image"
                                                  : result.error());
                }
                const bool flip_y = result->metadata.flip_y;
                return RenderedPanel{.image = std::move(result->image),
                                     .metadata = std::move(result->metadata),
                                     .flip_y = flip_y};
            }

            auto request = request_override
                               ? *request_override
                               : [&] {
                                     if (frame_settings.split_view_mode == SplitViewMode::NodeComparison &&
                                         panel_id) {
                                         const auto layouts = makeNodeComparisonPanelLayouts(
                                             render_size.x, frame_settings.split_position);
                                         const auto& layout = layouts[splitViewPanelIndex(*panel_id)];
                                         // Keep the projection in full-viewport coordinates while the
                                         // raster target is clipped; VkSplat subtracts this origin from
                                         // projected pixels after applying the full camera intrinsics.
                                         return buildViewportRenderRequest(
                                             frame_ctx,
                                             panel_size,
                                             &source_viewport,
                                             panel_id,
                                             {layout.panel.x, 0},
                                             render_size);
                                     }
                                     return buildViewportRenderRequest(
                                         frame_ctx, panel_size, &source_viewport, panel_id);
                                 }();
            if (comparison_node && comparison_node->node && scene_manager &&
                splitViewUsesNodeComparison(frame_settings.split_view_mode)) {
                const int visible_index =
                    comparison_node->splat_slot ? static_cast<int>(*comparison_node->splat_slot) : -1;
                applyNodeComparisonNodeScope(
                    request.scene,
                    request.filters,
                    request.overlay,
                    frame_ctx,
                    *comparison_node->node,
                    visible_index);
                scopeCustomEffectToSlot(request.custom_effect, visible_index);
            }
            if (node_visibility_override && scene_manager && !request.scene.transform_indices) {
                request.scene.transform_indices =
                    scene_manager->getScene().peekTransformIndices();
            }
            std::vector<std::uint32_t> lod_touched_chunks;
            const bool skip_combined_lod =
                model_override != nullptr && model_override != model;
            if (!skip_combined_lod && lod_controller_ && lod_controller_->hasTree()) {
                lod_controller_->advanceTransition();
                const bool lod_transition_active = lod_controller_->transitionActive();
                if (lod_transition_active) {
                    notifyAsyncLodResultsReady();
                }
                const auto& selected = frame_settings.lod_enabled
                                           ? lod_controller_->selectedIndices()
                                           : lod_controller_->fullQualityIndices();
                if (!selected.empty()) {
                    request.lod_indices = selected.data();
                    if (frame_settings.lod_enabled && lod_transition_active) {
                        const auto& weights = lod_controller_->selectedWeights();
                        if (weights.size() == selected.size()) {
                            request.lod_weights = weights.data();
                        }
                    }
                    if (lod_controller_->pageMappingActive()) {
                        const auto& logical = frame_settings.lod_enabled
                                                  ? lod_controller_->selectedLogicalIndices()
                                                  : lod_controller_->fullQualityLogicalIndices();
                        if (logical.size() == selected.size()) {
                            request.lod_logical_indices = logical.data();
                        }
                    }
                    if (frame_settings.lod_debug_colors) {
                        const auto& levels = frame_settings.lod_enabled
                                                 ? lod_controller_->selectedLevels()
                                                 : lod_controller_->fullQualityLevels();
                        if (levels.size() == selected.size()) {
                            request.lod_levels = levels.data();
                        }
                    }
                    request.lod_count = selected.size();
                    request.lod_selection_hash = lod_controller_->selectionHash();
                    request.lod_generation = lod_controller_->statsGeneration();
                    lod_touched_chunks = lod_controller_->touchedChunks();
                    request.lod_touched_chunks = lod_touched_chunks.data();
                    request.lod_touched_chunk_count = lod_touched_chunks.size();
                    request.lod_debug_mode = frame_settings.lod_debug_colors;
                }
            }
            std::vector<glm::mat4> transforms_storage;
            if (model_transforms_override) {
                request.scene.model_transforms = model_transforms_override;
            } else if (!request.scene.model_transforms) {
                transforms_storage = {glm::mat4(1.0f)};
                request.scene.model_transforms = &transforms_storage;
            }
            if (node_visibility_override) {
                request.scene.node_visibility_mask = *node_visibility_override;
            }
            request.raster_backend =
                lfs::rendering::normalizeViewerRasterBackend(request.raster_backend, request.gut);
            request.gut = lfs::rendering::isGutBackend(request.raster_backend);

            const bool vksplat_panel_supported =
                vksplat_output_slot.has_value() &&
                context.vulkan_context != nullptr &&
                lfs::rendering::isVkSplatBackend(request.raster_backend);
            if (vksplat_panel_supported) {
                if (!vksplat_viewport_renderer_) {
                    vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
                }
                const bool force_input_upload =
                    (frame_dirty & DirtyFlag::SPLATS) != 0 && !vksplat_inputs_forced_this_frame;
                LOG_TIMER("vksplat.split_panel.render");
                auto result = vksplat_viewport_renderer_->render(
                    *context.vulkan_context,
                    *panel_model,
                    request,
                    force_input_upload,
                    *vksplat_output_slot,
                    synchronize_vksplat_input_upload);
                if (result) {
                    if (force_input_upload) {
                        vksplat_inputs_forced_this_frame = true;
                    }
                    note_lod_page_generation(result->lod_page_generation);
                    note_vksplat_render_progress(*result);
                    latest_vksplat_completion_semaphore = result->completion_semaphore;
                    latest_vksplat_completion_value = result->completion_value;
                    lfs::rendering::FrameMetadata metadata{};
                    metadata.valid = true;
                    metadata.flip_y = result->flip_y;
                    lfs::vis::VulkanDepthBlitParams depth_blit;
                    if (result->depth_image_view != VK_NULL_HANDLE) {
                        depth_blit.external_image_view = result->depth_image_view;
                        depth_blit.external_image_generation = result->depth_generation;
                        depth_blit.depth_is_ndc = false;
                        depth_blit.flip_y = result->flip_y;
                        setLinearDepthBlitProjection(depth_blit, request.frame_view.orthographic,
                                                     request.frame_view.near_plane, request.frame_view.far_plane);
                        const glm::ivec2 depth_alloc =
                            result->alloc_size.x > 0 && result->alloc_size.y > 0
                                ? result->alloc_size
                                : result->size;
                        depth_blit.uv_scale = outputUvScale(result->size, depth_alloc);
                        depth_blit.uv_clamp_max = outputUvClampMax(result->size, depth_alloc);
                    }
                    return RenderedPanel{.image = nullptr,
                                         .metadata = std::move(metadata),
                                         .external_image_view = result->image_view,
                                         .external_image_generation = result->generation,
                                         .depth_blit = std::move(depth_blit),
                                         .flip_y = result->flip_y,
                                         .size = result->size,
                                         .alloc_size = result->alloc_size};
                }
                return std::unexpected(result.error());
            }

            if (!context.vulkan_context) {
                return std::unexpected("VkSplat split-view panel requires an active Vulkan context");
            }
            return std::unexpected("VkSplat split-view panel did not receive an output slot");
        };

        const auto make_split_panel =
            [](const RenderedPanel& panel,
               const float start,
               const float end,
               const bool normalize_x_to_panel) {
                const glm::ivec2 valid = panel.size;
                // Readback tensors are tightly sized. Only the external image
                // retains the renderer's allocation padding; cached frames may
                // display the tensor through the staging-upload fallback.
                const glm::ivec2 alloc =
                    panel.external_image_view != VK_NULL_HANDLE &&
                            panel.alloc_size.x > 0 && panel.alloc_size.y > 0
                        ? panel.alloc_size
                        : valid;
                return VulkanSplitViewPanel{
                    .image = panel.image,
                    .start_position = start,
                    .end_position = end,
                    .normalize_x_to_panel = normalize_x_to_panel,
                    .flip_y = panel.flip_y,
                    .external_image_view = panel.external_image_view,
                    .external_image_generation = panel.external_image_generation,
                    .depth_blit = panel.depth_blit,
                    .uv_scale = outputUvScale(valid, alloc),
                    .uv_clamp_max = outputUvClampMax(valid, alloc),
                    .texcoord_scale = {1.0f, 1.0f},
                    .texcoord_offset = {0.0f, 0.0f},
                };
            };
        const auto make_placeholder_panel =
            [](const glm::ivec2 size, const glm::vec3 tint) {
                lfs::rendering::FrameMetadata metadata{};
                metadata.valid = true;
                metadata.flip_y = false;
                return RenderedPanel{
                    .image = makeGTComparePlaceholderTensor(size, tint),
                    .metadata = std::move(metadata),
                    .flip_y = false,
                };
            };

        if (splitViewUsesGTComparison(frame_settings.split_view_mode) && scene_manager &&
            (has_visible_gaussian_model || has_point_cloud)) {
            auto& scene = scene_manager->getScene();
            std::shared_ptr<lfs::core::Camera> camera;
            if (frame_ctx.current_camera_id >= 0) {
                camera = scene.getCameraByUid(frame_ctx.current_camera_id);
            }
            if (scene.cameraListGeneration() != gt_camera_index_generation_ ||
                gt_camera_index_scene_ != &scene) {
                gt_camera_index_cameras_ = scene.getAllCameras();
                gt_camera_index_by_uid_.clear();
                gt_camera_index_by_uid_.reserve(gt_camera_index_cameras_.size());
                for (std::size_t index = 0; index < gt_camera_index_cameras_.size(); ++index) {
                    if (gt_camera_index_cameras_[index]) {
                        gt_camera_index_by_uid_.emplace(
                            gt_camera_index_cameras_[index]->uid(), index);
                    }
                }
                gt_camera_index_scene_ = &scene;
                gt_camera_index_generation_ = scene.cameraListGeneration();
            }
            if (!camera && !gt_camera_index_cameras_.empty()) {
                for (const auto& candidate : gt_camera_index_cameras_) {
                    if (candidate) {
                        camera = candidate;
                        break;
                    }
                }
            }

            if (camera) {
                try {
                    const auto* params_mgr = services().paramsOrNull();
                    const bool undistort_enabled =
                        params_mgr && params_mgr->getActiveParams().undistort;
                    const auto resolved_view = detail::resolveGTComparisonCameraView(
                        camera, frame_ctx.current_camera_view_index, undistort_enabled);
                    const int active_view_index = resolved_view.active_view_index;
                    const std::shared_ptr<lfs::core::Camera>& active_camera = resolved_view.active_camera;
                    const GTComparisonMode gt_mode = frame_settings.gt_comparison_mode;
                    const glm::ivec2 preview_gt_size =
                        detail::gtComparisonPreviewSize(*active_camera, gt_comparison_size);
                    std::shared_ptr<lfs::core::Tensor> gt_image;
                    std::string gt_error;
                    bool gt_loading = false;
                    bool gt_content_size_provisional = true;
                    std::shared_ptr<lfs::io::PipelinedImageLoader> image_loader;
                    ShownInputLut input_lut;
                    if (gtComparisonUsesRGBReference(gt_mode)) {
                        input_lut = shownInputLut();
                    }
                    if (gtComparisonUsesRGBReference(gt_mode) && trainer_manager) {
                        if (const auto* trainer = trainer_manager->getTrainer()) {
                            image_loader = trainer->getActiveImageLoader();
                        }
                    }

                    if (!input_lut.error.empty()) {
                        gt_error = input_lut.error;
                    } else if (auto gt_request = buildGTComparisonImageRequest(
                                   camera->uid(), active_view_index, *active_camera, preview_gt_size,
                                   frame_settings, active_camera, image_loader, input_lut.lut)) {
                        // GT comparison loads a viewport-scaled preview. Do not publish that
                        // transient size on the shared camera; training uses image dimensions
                        // as its raster target and may be running concurrently.
                        const auto lookup = getOrQueueGTComparisonImage(std::move(*gt_request));
                        gt_image = lookup.image;
                        gt_content_size_provisional = lookup.status != GTComparisonImageStatus::Ready;
                        if (lookup.status == GTComparisonImageStatus::Loading) {
                            markDirty(DirtyFlag::SPLIT_VIEW, lfs::vis::FrameReason::SettingsChange);
                            if (lookup.stale_image && !lookup.grace_elapsed) {
                                gt_image = lookup.stale_image;
                            } else {
                                gt_loading = true;
                            }
                        } else if (lookup.status == GTComparisonImageStatus::Failed) {
                            gt_error = lookup.error.empty()
                                           ? (gtComparisonUsesRGBReference(gt_mode)
                                                  ? "RGB GT comparison could not load the source image"
                                                  : (gt_mode == GTComparisonMode::Depth
                                                         ? "Depth GT comparison could not load the camera depth map"
                                                         : "Normal GT comparison could not load the camera normal map"))
                                           : lookup.error;
                        }

                        // Neighbor decodes would compete with starting or running training for VRAM
                        // and GPU time. A paused run keeps them, so stepping through cameras stays fast.
                        const bool training_uses_gpu =
                            trainer_manager && (trainer_manager->isRunning() ||
                                                trainer_manager->getState() == TrainingState::Starting);
                        if (!training_uses_gpu && gtComparisonUsesRGBReference(gt_mode)) {
                            const auto current_camera_it = gt_camera_index_by_uid_.find(camera->uid());
                            if (current_camera_it != gt_camera_index_by_uid_.end() &&
                                !gt_camera_index_cameras_.empty()) {
                                const auto current_index = current_camera_it->second;
                                const auto queue_neighbor = [&](const int direction) {
                                    for (std::size_t offset = 1;
                                         offset <= gt_camera_index_cameras_.size();
                                         ++offset) {
                                        const auto delta = direction * static_cast<int>(offset);
                                        const auto index = static_cast<std::size_t>(
                                            (static_cast<int>(current_index) + delta +
                                             static_cast<int>(gt_camera_index_cameras_.size()) * 2) %
                                            static_cast<int>(gt_camera_index_cameras_.size()));
                                        const auto& neighbor = gt_camera_index_cameras_[index];
                                        if (!neighbor || neighbor->uid() == camera->uid() ||
                                            neighbor->image_path().empty()) {
                                            continue;
                                        }
                                        const glm::ivec2 neighbor_size =
                                            detail::gtComparisonPreviewSize(*neighbor, gt_comparison_size);
                                        const bool neighbor_undistort =
                                            neighbor->is_undistort_precomputed() &&
                                            (lfs::core::is_view(neighbor->undistort_params()) ||
                                             neighbor->camera_model_type() !=
                                                 lfs::core::CameraModelType::EQUIRECTANGULAR);
                                        queueGTComparisonImagePrefetch({.camera_uid = neighbor->uid(),
                                                                        .mode = gt_mode,
                                                                        .image_path = neighbor->image_path(),
                                                                        .preview_max_dimension =
                                                                            std::max(neighbor_size.x, neighbor_size.y),
                                                                        .image_size = neighbor_size,
                                                                        .undistort_requested = neighbor_undistort,
                                                                        .undistort_params = neighbor_undistort
                                                                                                ? neighbor->undistort_params()
                                                                                                : lfs::core::UndistortParams{},
                                                                        .depth_visualization_mode = frame_settings.depth_visualization_mode,
                                                                        .background_color = frame_settings.background_color,
                                                                        .camera = neighbor,
                                                                        .image_loader = image_loader,
                                                                        .input_lut = input_lut.lut});
                                        break;
                                    }
                                };
                                queue_neighbor(-1);
                                queue_neighbor(1);
                            }
                        }
                    } else if (gtComparisonUsesRGBReference(gt_mode)) {
                        gt_error = "RGB GT comparison requires a source image";
                    } else if (gt_mode == GTComparisonMode::Depth) {
                        gt_error = "Depth GT comparison requires a depth map for the selected camera";
                    } else {
                        gt_error = "Normal GT comparison requires a normal map for the selected camera";
                    }

                    const bool gt_placeholder = !gt_image || !gt_image->is_valid();
                    if (gt_placeholder) {
                        if (!gt_loading) {
                            LOG_DEBUG("{}",
                                      gt_error.empty() ? "GT comparison could not load ground-truth data" : gt_error);
                        }
                        const glm::vec3 placeholder_color =
                            gt_loading ? glm::vec3(0.09f) : glm::vec3(0.16f, 0.035f, 0.050f);
                        auto& placeholder = gt_loading ? gt_comparison_loading_placeholder_
                                                       : gt_comparison_failed_placeholder_;
                        auto& placeholder_size = gt_loading ? gt_comparison_loading_placeholder_size_
                                                            : gt_comparison_failed_placeholder_size_;
                        if (!placeholder || placeholder_size != preview_gt_size) {
                            placeholder = makeGTComparePlaceholderTensor(preview_gt_size, placeholder_color);
                            placeholder_size = preview_gt_size;
                        }
                        gt_image = placeholder;
                    }

                    if (gt_image && gt_image->is_valid()) {
                        const auto gt_layout = lfs::rendering::detectImageLayout(*gt_image);
                        if (gt_layout == lfs::rendering::ImageLayout::Unknown) {
                            render_error = "GT comparison produced an unsupported ground-truth image layout";
                        } else {
                            const glm::ivec2 gt_size{
                                lfs::rendering::imageWidth(*gt_image, gt_layout),
                                lfs::rendering::imageHeight(*gt_image, gt_layout)};
                            const glm::ivec2 render_gt_size{
                                std::max(static_cast<int>(std::lround(
                                             static_cast<float>(gt_size.x) * scale /
                                             std::max(gt_comparison_scale, 1.0e-6f))),
                                         1),
                                std::max(static_cast<int>(std::lround(
                                             static_cast<float>(gt_size.y) * scale /
                                             std::max(gt_comparison_scale, 1.0e-6f))),
                                         1)};

                            auto request = buildViewportRenderRequest(frame_ctx, render_gt_size);
                            const glm::mat4 scene_transform =
                                detail::currentSceneTransform(scene_manager, camera->uid());
                            const auto render_camera =
                                detail::buildGTRenderCamera(*active_camera, render_gt_size, scene_transform);
                            if (render_camera) {
                                request.frame_view.rotation = render_camera->rotation;
                                request.frame_view.translation = render_camera->translation;
                                request.frame_view.intrinsics_override = render_camera->intrinsics;
                                request.frame_view.orthographic = false;
                                request.frame_view.ortho_scale = lfs::rendering::DEFAULT_ORTHO_SCALE;
                                request.equirectangular = render_camera->equirectangular;
                                if (request.equirectangular) {
                                    request.raster_backend = lfs::rendering::GaussianRasterBackend::ThreeDgut;
                                    request.gut = true;
                                }
                            }

                            const bool gt_rgba_solid_composite = [&]() {
                                if (!camera || !camera->has_alpha() || !trainer_manager)
                                    return false;
                                const auto* trainer = trainer_manager->getTrainer();
                                if (!trainer)
                                    return false;
                                const auto& opt = trainer->getParams().optimization;
                                return opt.mask_mode == lfs::core::param::MaskMode::None && opt.use_alpha_as_mask;
                            }();
                            const bool gt_composite_skysphere =
                                gtComparisonUsesRGBReference(gt_mode) &&
                                frame_settings.environment_mode == EnvironmentBackgroundMode::Skysphere &&
                                has_learned_skybox &&
                                render_camera.has_value() &&
                                !gt_rgba_solid_composite &&
                                !frame_settings.point_cloud_mode &&
                                has_visible_gaussian_model;
                            if (gt_composite_skysphere) {
                                request.transparent_background = true;
                            }

                            RenderedPanel compare_panel{};
                            std::string compare_error;
                            bool compare_placeholder = false;

                            if (!gtComparisonUsesRGBReference(gt_mode)) {
                                // Overlay-only follow-ups deliver the pending image without
                                // starting another readback. Preserve real changes that arrive
                                // while the previous camera's ticket is still in flight.
                                gt_async_refresh_pending_ |=
                                    (frame_dirty & ~(DirtyFlag::OVERLAY | DirtyFlag::SPLIT_POSITION)) != 0;
                                // #1574 hold-then-swap: never host-wait the GT depth ticket on the
                                // render thread. Poll any outstanding ticket; swap into the held
                                // display when Ready; submit at most one new ticket when free. The
                                // panel keeps the previous display until the new one is ready.
                                const auto clear_gt_async_ticket = [this]() {
                                    // Detach dest under the ring lock before freeing host
                                    // storage; markFailed keeps pins until timeline reclaim.
                                    if (gt_async_depth_ticket_ != 0 && vksplat_viewport_renderer_) {
                                        vksplat_viewport_renderer_->abandonReadbackTicket(
                                            gt_async_depth_ticket_);
                                    }
                                    gt_async_depth_ticket_ = 0;
                                    gt_async_depth_dest_ = {};
                                    gt_async_ticket_mode_ = GTComparisonMode::RGB;
                                    gt_async_ticket_intrinsics_.reset();
                                    gt_async_ticket_flip_y_ = false;
                                    gt_async_ticket_metadata_ = {};
                                };
                                const auto apply_gt_async_ready =
                                    [this, &frame_settings, &clear_gt_async_ticket]()
                                    -> std::expected<void, std::string> {
                                    if (gt_async_depth_ticket_ == 0 || !vksplat_viewport_renderer_) {
                                        return {};
                                    }
                                    const auto polled =
                                        vksplat_viewport_renderer_->pollReadbackTicket(gt_async_depth_ticket_);
                                    if (!polled) {
                                        const std::string err = polled.error();
                                        clear_gt_async_ticket();
                                        return std::unexpected(err);
                                    }
                                    if (*polled == VksplatViewportRenderer::ReadbackTicketStatus::NotReady) {
                                        return {};
                                    }
                                    if (*polled != VksplatViewportRenderer::ReadbackTicketStatus::Ready) {
                                        clear_gt_async_ticket();
                                        return std::unexpected("GT depth ticket finished without Ready delivery");
                                    }
                                    auto display = gt_async_ticket_mode_ == GTComparisonMode::Depth
                                                       ? makeDepthDisplayTensor(gt_async_depth_dest_, frame_settings)
                                                       : (gt_async_ticket_intrinsics_.has_value()
                                                              ? makeNormalDisplayFromDepthTensor(
                                                                    gt_async_depth_dest_,
                                                                    *gt_async_ticket_intrinsics_)
                                                              : std::shared_ptr<lfs::core::Tensor>{});
                                    if (!display || !display->is_valid()) {
                                        clear_gt_async_ticket();
                                        return std::unexpected(
                                            gt_async_ticket_mode_ == GTComparisonMode::Depth
                                                ? "Depth GT comparison could not visualize rendered depth"
                                                : "Normal GT comparison could not derive rendered normals");
                                    }
                                    gt_async_held_display_ = std::move(display);
                                    split_right_image_generation_ =
                                        (split_right_image_generation_ + 1) |
                                        gt_comparison_detail::SPLIT_RIGHT_GENERATION_BIT;
                                    gt_async_held_flip_y_ = gt_async_ticket_flip_y_;
                                    gt_async_held_metadata_ = gt_async_ticket_metadata_;
                                    clear_gt_async_ticket();
                                    return {};
                                };

                                if (!has_visible_gaussian_model || frame_settings.point_cloud_mode) {
                                    compare_error =
                                        "Normal/depth GT comparison requires a visible Gaussian model in splat mode";
                                    if (gt_async_depth_ticket_ != 0 && vksplat_viewport_renderer_) {
                                        (void)vksplat_viewport_renderer_->waitReadbackTicket(gt_async_depth_ticket_);
                                        clear_gt_async_ticket();
                                    }
                                    gt_async_held_display_.reset();
                                } else if (!context.vulkan_context) {
                                    compare_error = "Normal/depth GT comparison requires an active Vulkan context";
                                } else if (!render_camera) {
                                    compare_error = "Normal/depth GT comparison could not build the GT render camera";
                                } else if (gt_mode == GTComparisonMode::Normal &&
                                           !request.frame_view.intrinsics_override.has_value()) {
                                    compare_error = "Normal GT comparison requires pinhole camera intrinsics";
                                } else {
                                    if (!vksplat_viewport_renderer_) {
                                        vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
                                    }
                                    if (const auto ready = apply_gt_async_ready(); !ready) {
                                        compare_error = ready.error();
                                    }

                                    // Size/mode change while a ticket is in flight: bounded-wait it
                                    // (wait delivers into dest), then promote to held and re-submit.
                                    if (compare_error.empty() && gt_async_depth_ticket_ != 0 &&
                                        (gt_async_ticket_mode_ != gt_mode ||
                                         !gt_async_depth_dest_.is_valid() ||
                                         static_cast<int>(gt_async_depth_dest_.size(0)) != render_gt_size.y ||
                                         static_cast<int>(gt_async_depth_dest_.size(1)) != render_gt_size.x)) {
                                        if (const auto waited =
                                                vksplat_viewport_renderer_->waitReadbackTicket(gt_async_depth_ticket_);
                                            !waited) {
                                            compare_error = waited.error();
                                            clear_gt_async_ticket();
                                        } else {
                                            // waitReadbackTicket already delivered into dest.
                                            const bool dest_matches_panel =
                                                gt_async_depth_dest_.is_valid() &&
                                                static_cast<int>(gt_async_depth_dest_.size(0)) == render_gt_size.y &&
                                                static_cast<int>(gt_async_depth_dest_.size(1)) == render_gt_size.x;
                                            if (dest_matches_panel) {
                                                auto display =
                                                    gt_async_ticket_mode_ == GTComparisonMode::Depth
                                                        ? makeDepthDisplayTensor(gt_async_depth_dest_, frame_settings)
                                                        : (gt_async_ticket_intrinsics_.has_value()
                                                               ? makeNormalDisplayFromDepthTensor(
                                                                     gt_async_depth_dest_,
                                                                     *gt_async_ticket_intrinsics_)
                                                               : std::shared_ptr<lfs::core::Tensor>{});
                                                if (display && display->is_valid()) {
                                                    gt_async_held_display_ = std::move(display);
                                                    split_right_image_generation_ =
                                                        (split_right_image_generation_ + 1) |
                                                        gt_comparison_detail::SPLIT_RIGHT_GENERATION_BIT;
                                                    gt_async_held_flip_y_ = gt_async_ticket_flip_y_;
                                                    gt_async_held_metadata_ = gt_async_ticket_metadata_;
                                                }
                                            } else {
                                                gt_async_held_display_.reset();
                                            }
                                            clear_gt_async_ticket();
                                        }
                                    }

                                    if (compare_error.empty() && gt_async_depth_ticket_ == 0 &&
                                        gt_async_refresh_pending_) {
                                        request.depth_view = false;
                                        vksplat_viewport_renderer_->setDepthCaptureMode(true, true);
                                        struct DepthCaptureModeGuard {
                                            VksplatViewportRenderer* renderer = nullptr;
                                            ~DepthCaptureModeGuard() {
                                                if (renderer) {
                                                    renderer->setDepthCaptureMode(false);
                                                }
                                            }
                                        } depth_capture_guard{vksplat_viewport_renderer_.get()};

                                        auto rendered = render_panel_image(
                                            context.viewport,
                                            render_gt_size,
                                            std::nullopt,
                                            std::nullopt,
                                            nullptr,
                                            nullptr,
                                            VksplatViewportRenderer::OutputSlot::Preview,
                                            &request);
                                        if (!rendered) {
                                            compare_error = rendered.error();
                                        } else {
                                            gt_async_depth_dest_ = lfs::core::Tensor::empty(
                                                {static_cast<std::size_t>(render_gt_size.y),
                                                 static_cast<std::size_t>(render_gt_size.x)},
                                                lfs::core::Device::CPU,
                                                lfs::core::DataType::Float32);
                                            if (!gt_async_depth_dest_.is_valid()) {
                                                compare_error =
                                                    "VkSplat GT comparison failed to allocate depth destination";
                                            } else {
                                                auto ticket =
                                                    vksplat_viewport_renderer_->submitReadOutputDepthImageTicket(
                                                        *context.vulkan_context,
                                                        VksplatViewportRenderer::OutputSlot::Preview,
                                                        gt_async_depth_dest_);
                                                if (!ticket) {
                                                    compare_error = ticket.error();
                                                    gt_async_depth_dest_ = {};
                                                } else {
                                                    gt_async_depth_ticket_ = *ticket;
                                                    gt_async_refresh_pending_ = false;
                                                    gt_async_ticket_mode_ = gt_mode;
                                                    gt_async_ticket_intrinsics_ =
                                                        request.frame_view.intrinsics_override;
                                                    gt_async_ticket_flip_y_ = rendered->flip_y;
                                                    gt_async_ticket_metadata_ = rendered->metadata;
                                                }
                                            }
                                        }
                                    }

                                    if (gt_async_depth_ticket_ != 0) {
                                        markDirty(DirtyFlag::OVERLAY, FrameReason::AsyncCompletion,
                                                  "gt_depth_readback");
                                    }

                                    if (gt_async_held_display_ && gt_async_held_display_->is_valid()) {
                                        compare_panel.image = gt_async_held_display_;
                                        compare_panel.metadata = gt_async_held_metadata_;
                                        compare_panel.flip_y = gt_async_held_flip_y_;
                                        compare_panel.external_image_view = VK_NULL_HANDLE;
                                        compare_panel.external_image_generation = 0;
                                        compare_panel.size = render_gt_size;
                                    }

                                    LOG_PERF(
                                        "vksplat.readback.gt_compare outstanding_tickets={} "
                                        "ring_full_waits={} cell_pin_waits={} has_held={}",
                                        vksplat_viewport_renderer_->outstandingReadbackTickets(),
                                        vksplat_viewport_renderer_->readbackRingFullWaitCount(),
                                        vksplat_viewport_renderer_->readbackCellPinWaitCount(),
                                        gt_async_held_display_ && gt_async_held_display_->is_valid());
                                }
                            } else {
                                // Leaving depth/normal: drain any outstanding async GT ticket.
                                if (gt_async_depth_ticket_ != 0 && vksplat_viewport_renderer_) {
                                    (void)vksplat_viewport_renderer_->waitReadbackTicket(gt_async_depth_ticket_);
                                    vksplat_viewport_renderer_->abandonReadbackTicket(gt_async_depth_ticket_);
                                    gt_async_depth_ticket_ = 0;
                                    gt_async_depth_dest_ = {};
                                }
                                gt_async_held_display_.reset();
                                gt_async_refresh_pending_ = false;
                                const bool use_point_cloud_compare =
                                    frame_settings.point_cloud_mode || !has_visible_gaussian_model;
                                if (use_point_cloud_compare && has_visible_gaussian_model) {
                                    auto point_request = buildPointCloudRenderRequest(
                                        frame_ctx, render_gt_size, frame_ctx.scene_state.model_transforms);
                                    point_request.frame_view = request.frame_view;
                                    if (auto auxiliary_engine = ensure_auxiliary_rendering_engine(); auxiliary_engine) {
                                        auto rendered = (*auxiliary_engine)->renderPointCloudImage(*model, point_request);
                                        if (rendered && rendered->image) {
                                            const bool flip_y = rendered->metadata.flip_y;
                                            compare_panel = RenderedPanel{.image = std::move(rendered->image),
                                                                          .metadata = std::move(rendered->metadata),
                                                                          .flip_y = flip_y};
                                        } else {
                                            compare_error = rendered ? "Point-cloud GT comparison render returned no image"
                                                                     : rendered.error();
                                        }
                                    } else {
                                        compare_error = auxiliary_engine.error();
                                    }
                                } else if (use_point_cloud_compare && has_point_cloud) {
                                    const bool use_multi_pc = frame_ctx.scene_state.point_cloud_model_transforms.size() > 1;
                                    const std::vector<glm::mat4> single_pc_transforms = {
                                        frame_ctx.scene_state.point_cloud_transform};
                                    const auto& point_cloud_transforms = use_multi_pc
                                                                             ? frame_ctx.scene_state.point_cloud_model_transforms
                                                                             : single_pc_transforms;
                                    auto point_request = buildPointCloudRenderRequest(
                                        frame_ctx, render_gt_size, point_cloud_transforms);
                                    if (use_multi_pc) {
                                        point_request.scene.transform_indices = frame_ctx.scene_state.point_cloud_transform_indices;
                                        point_request.scene.node_visibility_mask = frame_ctx.scene_state.point_cloud_visibility_mask;
                                    }
                                    point_request.frame_view = request.frame_view;
                                    if (auto auxiliary_engine = ensure_auxiliary_rendering_engine(); auxiliary_engine) {
                                        auto rendered = (*auxiliary_engine)->renderPointCloudImage(*frame_ctx.scene_state.point_cloud, point_request);
                                        if (rendered && rendered->image) {
                                            const bool flip_y = rendered->metadata.flip_y;
                                            compare_panel = RenderedPanel{.image = std::move(rendered->image),
                                                                          .metadata = std::move(rendered->metadata),
                                                                          .flip_y = flip_y};
                                        } else {
                                            compare_error = rendered ? "Raw point-cloud GT comparison render returned no image"
                                                                     : rendered.error();
                                        }
                                    } else {
                                        compare_error = auxiliary_engine.error();
                                    }
                                } else if (has_visible_gaussian_model) {
                                    auto rendered = render_panel_image(
                                        context.viewport,
                                        render_gt_size,
                                        std::nullopt,
                                        std::nullopt,
                                        nullptr,
                                        nullptr,
                                        VksplatViewportRenderer::OutputSlot::SplitRight,
                                        &request);
                                    if (rendered) {
                                        compare_panel = std::move(*rendered);
                                    } else {
                                        compare_error = rendered.error();
                                    }
                                } else {
                                    compare_error = "GT comparison requires a renderable Gaussian model or point cloud";
                                }
                            }

                            if (!compare_panel.image && compare_panel.external_image_view == VK_NULL_HANDLE &&
                                !compare_error.empty() &&
                                !(gtComparisonUsesRGBReference(gt_mode) &&
                                  isRetryableSharedScratchUnavailable(compare_error))) {
                                LOG_WARN("GT comparison using placeholder rendered panel: {}", compare_error);
                                compare_panel = make_placeholder_panel(gt_size, glm::vec3(0.035f, 0.045f, 0.070f));
                                compare_placeholder = true;
                            }

                            if (compare_panel.image || compare_panel.external_image_view != VK_NULL_HANDLE) {
                                if (gtComparisonUsesRGBReference(gt_mode)) {
                                    if (gt_composite_skysphere && !compare_placeholder && learned_skybox) {
                                        std::shared_ptr<lfs::core::Tensor> rgba_image = compare_panel.image;
                                        if (!rgba_image &&
                                            compare_panel.external_image_view != VK_NULL_HANDLE &&
                                            vksplat_viewport_renderer_ &&
                                            context.vulkan_context) {
                                            auto read = vksplat_viewport_renderer_->readOutputImageRgba(
                                                *context.vulkan_context,
                                                VksplatViewportRenderer::OutputSlot::SplitRight);
                                            if (read && *read) {
                                                // SplitRight stores premultiplied RGBA on GPU; convert once to
                                                // straight alpha before straight-alpha skybox compositing.
                                                rgba_image = unpremultiplyRgbaToStraight(*read);
                                            } else {
                                                LOG_WARN("VkSplat GT comparison skysphere readback failed: {}",
                                                         read ? "missing image payload" : read.error());
                                            }
                                        }
                                        if (rgba_image && rgba_image->is_valid() && rgba_image->ndim() == 3 &&
                                            (rgba_image->size(2) == 4 || rgba_image->size(0) == 4)) {
                                            const bool is_hwc = rgba_image->size(2) == 4;
                                            const int img_h = static_cast<int>(is_hwc ? rgba_image->size(0) : rgba_image->size(1));
                                            const int img_w = static_cast<int>(is_hwc ? rgba_image->size(1) : rgba_image->size(2));
                                            lfs::rendering::EnvironmentCompositeBandParams env_params{};
                                            env_params.camera_rotation = render_camera->rotation;
                                            env_params.full_size = {img_w, img_h};
                                            env_params.equirectangular_view = render_camera->equirectangular;
                                            env_params.orthographic = false;
                                            env_params.exposure = frame_settings.environment_exposure;
                                            env_params.rotation_degrees = frame_settings.environment_rotation_degrees;
                                            env_params.skybox_world_to_data = skyboxWorldToData(frame_ctx.scene_state);
                                            if (render_camera->intrinsics.has_value()) {
                                                const float sx = static_cast<float>(img_w) /
                                                                 static_cast<float>(std::max(render_gt_size.x, 1));
                                                const float sy = static_cast<float>(img_h) /
                                                                 static_cast<float>(std::max(render_gt_size.y, 1));
                                                env_params.focal_x = render_camera->intrinsics->focal_x * sx;
                                                env_params.focal_y = render_camera->intrinsics->focal_y * sy;
                                                env_params.center_x = render_camera->intrinsics->center_x * sx;
                                                env_params.center_y = render_camera->intrinsics->center_y * sy;
                                            } else {
                                                const auto [fx, fy] = lfs::rendering::computePixelFocalLengths(
                                                    {img_w, img_h}, frame_settings.focal_length_mm);
                                                env_params.focal_x = fx;
                                                env_params.focal_y = fy;
                                                env_params.center_x = static_cast<float>(img_w) * 0.5f;
                                                env_params.center_y = static_cast<float>(img_h) * 0.5f;
                                            }
                                            if (auto composited = lfs::rendering::compositeSkyboxOverRgbaFloat(
                                                    *learned_skybox, env_params, *rgba_image,
                                                    compare_panel.metadata.flip_y);
                                                composited) {
                                                compare_panel.image = std::make_shared<lfs::core::Tensor>(std::move(*composited));
                                                compare_panel.flip_y = compare_panel.metadata.flip_y;
                                                compare_panel.external_image_view = VK_NULL_HANDLE;
                                                compare_panel.external_image_generation = 0;
                                            } else {
                                                LOG_WARN("GT comparison skysphere composite failed: {}", composited.error());
                                            }
                                        }
                                    }
                                    bool compare_panel_ppisp_applied = false;
                                    if (!compare_panel.image &&
                                        compare_panel.external_image_view != VK_NULL_HANDLE &&
                                        frame_settings.apply_appearance_correction &&
                                        vksplat_viewport_renderer_ &&
                                        context.vulkan_context) {
                                        auto image = vksplat_viewport_renderer_->readOutputImage(
                                            *context.vulkan_context,
                                            VksplatViewportRenderer::OutputSlot::SplitRight);
                                        if (image && *image) {
                                            compare_panel.image = applyViewportAppearanceCorrection(
                                                std::move(*image),
                                                scene_manager,
                                                frame_settings,
                                                camera->uid());
                                            compare_panel.image = ensure_cuda_viewport_image(
                                                std::move(compare_panel.image),
                                                "VkSplat GT comparison PPISP correction");
                                            if (compare_panel.image && compare_panel.image->is_valid()) {
                                                compare_panel.flip_y = compare_panel.metadata.flip_y;
                                                compare_panel.external_image_view = VK_NULL_HANDLE;
                                                compare_panel.external_image_generation = 0;
                                                compare_panel_ppisp_applied = true;
                                            }
                                        } else {
                                            LOG_WARN("VkSplat GT comparison PPISP readback failed: {}",
                                                     image ? "missing image payload" : image.error());
                                        }
                                    }
                                    if (compare_panel.image && !compare_panel_ppisp_applied) {
                                        compare_panel.image = applyViewportAppearanceCorrection(
                                            std::move(compare_panel.image),
                                            scene_manager,
                                            frame_settings,
                                            camera->uid());
                                    }
                                }

                                if (gt_image) {
                                    const bool gt_undistorted =
                                        active_camera->is_undistort_precomputed() &&
                                        (lfs::core::is_view(active_camera->undistort_params()) ||
                                         active_camera->camera_model_type() != lfs::core::CameraModelType::EQUIRECTANGULAR);
                                    if (auto cuda_gt = ensure_cuda_gt_viewport_image(
                                            gt_image,
                                            camera->uid(),
                                            preview_gt_size,
                                            gt_undistorted,
                                            "GT comparison ground-truth display")) {
                                        gt_image = std::move(cuda_gt);
                                    }
                                }
                                if (compare_panel.image) {
                                    if (auto cuda_compare = ensure_cuda_viewport_image(
                                            compare_panel.image,
                                            "GT comparison rendered display")) {
                                        compare_panel.image = std::move(cuda_compare);
                                    }
                                }

                                const detail::SplitCompositeContentRect rect =
                                    detail::resolveSplitCompositeContentRect(gt_comparison_size, true, gt_size);
                                pending_split_view.enabled = true;
                                pending_split_view.loss_visualization =
                                    gtComparisonShowsLoss(gt_mode) && !gt_placeholder && !compare_placeholder;
                                pending_split_view.split_position = frame_settings.split_position;
                                pending_split_view.background = frame_settings.background_color;
                                pending_split_view.content_rect = {rect.x, rect.y, rect.width, rect.height};
                                pending_split_view.left = {std::move(gt_image), 0.0f, frame_settings.split_position, false, true};
                                pending_split_view.right =
                                    make_split_panel(compare_panel, frame_settings.split_position, 1.0f, false);
                                // Ground truth owns the left half without scene depth; preserve
                                // the rendered comparison panel's explicit Right-panel depth identity.
                                rendered_metadata = makeSplitMetadata(
                                    lfs::rendering::FrameMetadata{}, compare_panel.metadata, frame_settings.split_position);
                                rendered_image_contains_ground_truth = true;
                                if (render_camera) {
                                    rendered_gt_camera = GTComparisonGuideCamera{
                                        .camera = *render_camera,
                                        .render_size = render_gt_size,
                                        .content_size = gt_size,
                                        .coordinate_extent = gt_comparison_size,
                                        .camera_uid = camera->uid(),
                                        .requested_view_index = frame_ctx.current_camera_view_index,
                                        .active_view_index = active_view_index,
                                        .gt_mode = gt_mode,
                                        .undistort_enabled = undistort_enabled,
                                        .content_size_provisional = gt_content_size_provisional,
                                        .scene = &scene,
                                        .camera_list_generation = scene.cameraListGeneration(),
                                        .render_generation = scene.renderGeneration(),
                                        .gt_image_cache_generation =
                                            gt_comparison_image_cache_generation_.load(std::memory_order_acquire),
                                        .active_camera = active_camera};
                                }
                                std::string mode_label = "GT Compare";
                                const char* left_name = "Ground Truth";
                                const char* right_name = "Rendered";
                                if (gt_mode == GTComparisonMode::Depth) {
                                    mode_label = "GT Depth Compare";
                                    left_name = "GT Depth";
                                    right_name = "Rendered Depth";
                                } else if (gt_mode == GTComparisonMode::Normal) {
                                    mode_label = "GT Normal Compare";
                                    left_name = "GT Normal";
                                    right_name = "Rendered Normal";
                                } else if (gt_mode == GTComparisonMode::Loss) {
                                    mode_label = "GT Loss";
                                    left_name = "Loss";
                                    right_name = "";
                                    if (!pending_split_view.loss_visualization) {
                                        // Show a status panel, never an error heatmap of fabricated pixels.
                                        const auto placeholder = gt_placeholder ? pending_split_view.left.image
                                                                                : pending_split_view.right.image;
                                        pending_split_view.left = {placeholder, 0.0f, frame_settings.split_position, false, true};
                                        pending_split_view.right = {placeholder, frame_settings.split_position, 1.0f, false, true};
                                        mode_label = std::format("GT Loss - {}", LOC(gt_loading ? "status.loading"
                                                                                                : "gt_compare.unavailable"));
                                    }
                                }
                                rendered_split_info = SplitViewInfo{
                                    .enabled = true,
                                    .mode_label = mode_label,
                                    .detail_label = camera->image_name(),
                                    .left_name = left_name,
                                    .right_name = right_name};
                            } else {
                                render_error = compare_error;
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    render_error = std::format("GT comparison failed: {}", e.what());
                    LOG_WARN("{}", render_error);
                }
            }
        } else if (splitViewUsesIndependentPanels(frame_settings.split_view_mode)) {
            if (const auto layouts = split_view_service_.panelLayouts(frame_settings, render_size.x);
                layouts && render_size.x > 1) {
                const bool wipe = isSplitWipeActive();
                const auto render_panel = [&](const SplitViewPanelId panel, const Viewport& viewport,
                                              const VksplatViewportRenderer::OutputSlot output) {
                    const auto index = splitViewPanelIndex(panel);
                    // The wipe clips two full projections at presentation time.
                    const glm::ivec2 size = wipe ? render_size : glm::ivec2{std::max((*layouts)[index].width, 1), render_size.y};
                    const auto* overrides = independent_panel_overrides_ ? &independent_panel_overrides_->panels[index] : nullptr;
                    if (!overrides || !scene_manager)
                        return render_panel_image(viewport, size, panel, std::nullopt, nullptr, nullptr, output);

                    const auto& scene = scene_manager->getScene();
                    auto request = buildViewportRenderRequest(frame_ctx, size, &viewport, panel);
                    auto transforms = frame_ctx.scene_state.model_transforms;
                    std::vector<bool> visible(transforms.size(), false);
                    for (const auto& slot : scene.getVisibleSplatNodeSlots()) {
                        if (!slot.node || slot.slot_index >= transforms.size())
                            continue;
                        visible[slot.slot_index] = std::find(overrides->visible_nodes.begin(), overrides->visible_nodes.end(),
                                                             slot.node->uuid) != overrides->visible_nodes.end();
                        for (const auto& [uuid, transform] : overrides->transforms) {
                            if (slot.node->uuid == uuid)
                                transforms[slot.slot_index] = transform * transforms[slot.slot_index];
                        }
                    }
                    return render_panel_image(viewport, size, panel, visible, nullptr, &transforms, output, &request);
                };
                const auto shared_scratch_group =
                    (synchronize_vksplat_input_upload && vksplat_viewport_renderer_)
                        ? vksplat_viewport_renderer_->scopedSharedScratchGroup()
                        : VksplatViewportRenderer::ScopedSharedScratchGroup{};
                auto left = render_panel(SplitViewPanelId::Left, context.viewport,
                                         VksplatViewportRenderer::OutputSlot::SplitLeft);
                decltype(left) right =
                    left ? render_panel(SplitViewPanelId::Right,
                                        wipe ? context.viewport : split_view_service_.secondaryViewport(),
                                        VksplatViewportRenderer::OutputSlot::SplitRight)
                         : std::unexpected(left.error());
                if (left && right) {
                    pending_split_view.enabled = true;
                    pending_split_view.split_position = frame_settings.split_position;
                    pending_split_view.background = frame_settings.background_color;
                    pending_split_view.content_rect = {0, 0, render_size.x, render_size.y};
                    pending_split_view.left = make_split_panel(
                        *left, (*layouts)[0].start_position, (*layouts)[0].end_position, !wipe);
                    pending_split_view.right = make_split_panel(
                        *right, (*layouts)[1].start_position, (*layouts)[1].end_position, !wipe);
                    rendered_metadata = makeSplitMetadata(left->metadata, right->metadata, frame_settings.split_position);
                    rendered_split_info = SplitViewInfo{
                        .enabled = true,
                        .mode_label = "Split View",
                        .detail_label = "Primary | Secondary",
                        .left_name = "Primary View",
                        .right_name = "Secondary View"};

                } else {
                    render_error = left ? right.error() : left.error();
                }
            }
        } else if (splitViewUsesNodeComparison(frame_settings.split_view_mode) && scene_manager &&
                   (has_visible_gaussian_model || has_point_cloud || has_comparison_point_cloud || has_meshes)) {
            const auto& scene = scene_manager->getScene();
            const auto pair = resolveNodeComparisonPair(
                scene,
                frame_settings.split_view_offset,
                frame_settings.split_view_left_node_id,
                frame_settings.split_view_right_node_id);
            if (pair) {
                const auto& left_node = pair->left;
                const auto& right_node = pair->right;
                const auto owned_model = [](const NodeComparisonNode& entry) -> const lfs::core::SplatData* {
                    return entry.node && hasRenderableGaussians(entry.node->model.get())
                               ? entry.node->model.get()
                               : nullptr;
                };
                const auto* const left_owned = owned_model(left_node);
                const auto* const right_owned = owned_model(right_node);
                const auto* const prepared_combined = scene.peekCombinedModel();
                // A mesh or point-cloud side renders no Gaussians via splat slots.
                const bool render_owned_nodes = (!left_node.splat_slot || left_owned) &&
                                                (!right_node.splat_slot || right_owned);
                const size_t slot_count = std::max(frame_ctx.scene_state.model_transforms.size(),
                                                   frame_ctx.scene_state.node_visibility_mask.size());
                const auto slot_available = [slot_count](const NodeComparisonNode& entry) {
                    return !entry.splat_slot || *entry.splat_slot < slot_count;
                };
                if (!left_node.node || !right_node.node) {
                    render_error = "Node comparison render slots are unavailable";
                } else if (!render_owned_nodes &&
                           (!hasRenderableGaussians(prepared_combined) ||
                            !slot_available(left_node) ||
                            !slot_available(right_node))) {
                    render_error = "Node comparison render slots are unavailable";
                } else {
                    std::vector<glm::mat4> left_transforms;
                    std::vector<glm::mat4> right_transforms;
                    const lfs::core::SplatData* left_model = nullptr;
                    const lfs::core::SplatData* right_model = nullptr;
                    const std::vector<glm::mat4>* left_transform_override = nullptr;
                    const std::vector<glm::mat4>* right_transform_override = nullptr;
                    std::optional<std::vector<bool>> left_visibility;
                    std::optional<std::vector<bool>> right_visibility;
                    if (render_owned_nodes) {
                        left_model = left_owned;
                        right_model = right_owned;
                        left_transforms = {scene_coords::nodeVisualizerWorldTransform(
                            scene, left_node.node->id)};
                        right_transforms = {scene_coords::nodeVisualizerWorldTransform(
                            scene, right_node.node->id)};
                        left_transform_override = &left_transforms;
                        right_transform_override = &right_transforms;
                    } else {
                        left_model = prepared_combined;
                        right_model = prepared_combined;
                        const auto only_slot = [slot_count](const NodeComparisonNode& entry) {
                            std::vector<bool> mask(slot_count, false);
                            if (entry.splat_slot) {
                                mask[*entry.splat_slot] = true;
                            }
                            return mask;
                        };
                        left_visibility = only_slot(left_node);
                        right_visibility = only_slot(right_node);
                    }

                    const auto comparison_layouts = makeNodeComparisonPanelLayouts(
                        render_size.x, frame_settings.split_position);
                    const auto& left_layout = comparison_layouts[0];
                    const auto& right_layout = comparison_layouts[1];

                    node_comparison_meshes = {
                        left_node.node->type == core::NodeType::MESH ? left_node.node->mesh.get() : nullptr,
                        right_node.node->type == core::NodeType::MESH ? right_node.node->mesh.get() : nullptr};
                    const auto render_comparison_node = [&](const NodeComparisonNode& entry,
                                                            const auto& layout,
                                                            const SplitViewPanelId panel,
                                                            const auto& visibility,
                                                            const core::SplatData* node_model,
                                                            const std::vector<glm::mat4>* transforms,
                                                            const auto output_slot)
                        -> lfs::Result<RenderedPanel> {
                        const lfs::LegacyErrorContext error_context{
                            .code = lfs::ErrorCode::Internal,
                            .domain = lfs::ErrorDomain::Rendering,
                            .operation = "render comparison panel",
                            .source = LFS_SOURCE_SITE_CURRENT()};
                        const glm::ivec2 size{std::max(layout.panel.width, 1), render_size.y};
                        if (entry.node->point_cloud || (entry.node->point_cloud_source && entry.node->model)) {
                            const std::vector<glm::mat4> cloud_transforms{
                                scene_coords::nodeVisualizerWorldTransform(scene, entry.node->id)};
                            auto request = buildPointCloudNodeRenderRequest(
                                frame_ctx, scene, *entry.node, size, cloud_transforms);
                            request.frame_view.subregion_origin = {layout.panel.x, 0};
                            request.frame_view.subregion_full_size = render_size;
                            auto engine = ensure_auxiliary_rendering_engine();
                            if (!engine)
                                return lfs::make_error({.code = lfs::ErrorCode::Unavailable,
                                                        .domain = lfs::ErrorDomain::Rendering,
                                                        .user_message = engine.error(),
                                                        .detection = LFS_SOURCE_SITE_CURRENT()});
                            auto result = entry.node->point_cloud
                                              ? (*engine)->renderPointCloudImage(*entry.node->point_cloud, request)
                                              : (*engine)->renderPointCloudImage(*entry.node->model, request);
                            if (!result || !result->image)
                                return lfs::make_error({.code = lfs::ErrorCode::Internal,
                                                        .domain = lfs::ErrorDomain::Rendering,
                                                        .user_message = result ? "Point-cloud comparison returned no image" : result.error(),
                                                        .detection = LFS_SOURCE_SITE_CURRENT()});
                            return RenderedPanel{.image = std::move(result->image),
                                                 .metadata = std::move(result->metadata),
                                                 .flip_y = result->metadata.flip_y};
                        }
                        if (entry.node->type == core::NodeType::SPLAT)
                            return lfs::from_legacy_expected(render_panel_image(
                                                                 context.viewport, size, panel, visibility, node_model, transforms,
                                                                 output_slot, nullptr, entry.node->point_cloud_source,
                                                                 render_owned_nodes ? &entry : nullptr),
                                                             error_context);
                        return mesh_background_panel();
                    };
                    const auto shared_scratch_group =
                        (synchronize_vksplat_input_upload && vksplat_viewport_renderer_)
                            ? vksplat_viewport_renderer_->scopedSharedScratchGroup()
                            : VksplatViewportRenderer::ScopedSharedScratchGroup{};
                    auto left = render_comparison_node(left_node, left_layout, SplitViewPanelId::Left,
                                                       left_visibility, left_model, left_transform_override,
                                                       VksplatViewportRenderer::OutputSlot::SplitLeft);
                    std::optional<lfs::Result<RenderedPanel>> right;
                    if (left) {
                        right.emplace(render_comparison_node(right_node, right_layout, SplitViewPanelId::Right,
                                                             right_visibility, right_model, right_transform_override,
                                                             VksplatViewportRenderer::OutputSlot::SplitRight));
                    }
                    if (left && right && *right) {
                        pending_split_view.enabled = true;
                        pending_split_view.split_position = frame_settings.split_position;
                        pending_split_view.background = frame_settings.background_color;
                        pending_split_view.content_rect = {0, 0, render_size.x, render_size.y};
                        pending_split_view.left = make_split_panel(
                            *left, left_layout.panel.start_position, left_layout.panel.end_position, false);
                        pending_split_view.right = make_split_panel(
                            **right, right_layout.panel.start_position, right_layout.panel.end_position, false);
                        pending_split_view.left.texcoord_scale = left_layout.texcoord_scale;
                        pending_split_view.left.texcoord_offset = left_layout.texcoord_offset;
                        pending_split_view.right.texcoord_scale = right_layout.texcoord_scale;
                        pending_split_view.right.texcoord_offset = right_layout.texcoord_offset;
                        rendered_metadata = makeSplitMetadata(left->metadata, (*right)->metadata, frame_settings.split_position);
                        rendered_split_info = SplitViewInfo{
                            .enabled = true,
                            .mode_label = "Split View",
                            .detail_label = std::format("{} | {}",
                                                        left_node.node->name,
                                                        right_node.node->name),
                            .left_name = left_node.node->name,
                            .right_name = right_node.node->name};
                    } else {
                        render_error = std::format(
                            "Node comparison panel rendering failed (left: {}; right: {})",
                            left ? "ok" : lfs::format_for_developer(left.error()),
                            !right ? "skipped after left panel failure"
                                   : (*right ? "ok" : lfs::format_for_developer(right->error())));
                    }
                }
            }
        }

        // Split-view panels borrow the trainer's shared rasterizer arena while
        // training. When the trainer holds it the panel render reports a retryable
        // "shared scratch busy" error; collapsing to the full-frame fallback would
        // drop the ground-truth panel for as long as the arena stays contended.
        // Keep the last good split frame instead, mirroring the single-view path,
        // and retry next frame once the arena frees.
        if (split_view_service_.isActive(frame_settings) && !pending_split_view.enabled &&
            synchronize_vksplat_input_upload && has_cached_viewport_output &&
            isRetryableSharedScratchUnavailable(render_error)) {
            noteTrainingPreviewDeferred(frame_dirty);
            queueSharedScratchRetry(vksplatSharedScratchRetryDirty(frame_dirty));
            defer_shared_scratch(render_error);
            render_lock.reset();
            LOG_DEBUG("Split-view shared scratch unavailable ({}); returning cached split image",
                      render_error);
            return cached_frame_result(true);
        }

        if (pending_split_view.enabled) {
            // Ground-truth comparisons deliberately preserve the reference image.
            // Other split panels use the reconstruction filter only after the
            // presentation pass confirmed that spatial reconstruction is active.
            const bool filter_reconstructed_panels =
                spatial_runtime_ready && !rendered_image_contains_ground_truth;
            pending_split_view.left.spatial_filter = filter_reconstructed_panels;
            pending_split_view.right.spatial_filter = filter_reconstructed_panels;
            // Keep reference sampling stable: rounding the letterbox at the
            // reduced scene resolution changes its size after presentation scaling.
            pending_split_view.coordinate_extent =
                rendered_image_contains_ground_truth ? gt_comparison_size : render_size;
            if (environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox)) {
                const bool independent = splitViewUsesIndependentPanels(frame_settings.split_view_mode) && !isSplitWipeActive();
                const glm::mat3 world_to_data = skyboxWorldToData(frame_ctx.scene_state);
                const auto panel_environment = [&](const Viewport& viewport, const VulkanSplitViewPanel& panel) {
                    const glm::ivec2 size = independent
                                                ? glm::ivec2{std::max(static_cast<int>(std::lround(
                                                                          (panel.end_position - panel.start_position) * render_size.x)),
                                                                      1),
                                                             render_size.y}
                                                : render_size;
                    return makeEnvironmentParams(
                        frame_ctx.makeFrameView(viewport, size), frame_settings, environment_map_path,
                        learned_skybox, world_to_data);
                };
                pending_split_view.left.environment = panel_environment(context.viewport, pending_split_view.left);
                pending_split_view.right.environment = panel_environment(
                    independent ? split_view_service_.secondaryViewport() : context.viewport, pending_split_view.right);
            }
        }

        const bool render_point_cloud = frame_settings.point_cloud_mode || !has_visible_gaussian_model;
        const auto release_inactive_point_cloud = [this, &context, &rendered_image, &pending_split_view]() {
            if (!point_cloud_vulkan_renderer_ && !point_cloud_colors_cache_.is_valid()) {
                return;
            }
            // An import check may still have to restore the point-cloud image on display.
            if (context.preparing_import) {
                return;
            }
            if (last_vulkan_context_ &&
                last_vulkan_context_->retiredFrameSubmitSerial() < point_cloud_last_frame_serial_) {
                return;
            }
            if (point_cloud_vulkan_renderer_ && !rendered_image && !pending_split_view.enabled) {
                unbindViewportSceneImage();
            }
            point_cloud_colors_cache_ = {};
            point_cloud_colors_cache_key_ = nullptr;
            point_cloud_colors_cache_size_ = 0;
            cached_point_cloud_filters_ = {};
            cached_point_cloud_preview_active_ = false;
            point_cloud_vulkan_renderer_.reset();
        };

        if (rendered_image || pending_split_view.enabled) {
            // Split-view paths populate pending_split_view directly; skip the
            // full-viewport fallback that would set rendered_image to a wrong-
            // sized tensor and squash the left panel through the scene interop.
        } else if (render_point_cloud &&
                   (!has_visible_gaussian_model || hasRenderableGaussians(model)) &&
                   ((frame_settings.point_cloud_mode && has_visible_gaussian_model) || has_point_cloud)) {
            // Edits write splat data in place behind the same tensor pointers; each one
            // advances point_cloud_data_revision_ (markDirty with SPLATS).
            const std::uint64_t data_revision = point_cloud_data_revision_.load(std::memory_order_relaxed);
            std::vector<glm::mat4> point_cloud_transforms_storage;
            const std::vector<glm::mat4>* transforms_for_request = nullptr;
            if (frame_settings.point_cloud_mode && has_visible_gaussian_model) {
                transforms_for_request = &frame_ctx.scene_state.model_transforms;
            } else if (frame_ctx.scene_state.point_cloud_model_transforms.size() > 1) {
                transforms_for_request = &frame_ctx.scene_state.point_cloud_model_transforms;
            } else {
                point_cloud_transforms_storage = {frame_ctx.scene_state.point_cloud_transform};
                transforms_for_request = &point_cloud_transforms_storage;
            }
            auto pc_request = buildPointCloudRenderRequest(
                frame_ctx, render_size, *transforms_for_request);
            if (!(frame_settings.point_cloud_mode && has_visible_gaussian_model) &&
                frame_ctx.scene_state.point_cloud_model_transforms.size() > 1) {
                pc_request.scene.transform_indices = frame_ctx.scene_state.point_cloud_transform_indices;
                pc_request.scene.node_visibility_mask = frame_ctx.scene_state.point_cloud_visibility_mask;
                pc_request.scene.dirty_ranges = &frame_ctx.scene_state.point_cloud_dirty_ranges;
                pc_request.scene.data_revision = frame_ctx.scene_state.point_cloud_revision;
                pc_request.scene.positions_revision = frame_ctx.scene_state.point_cloud_positions_revision;
                pc_request.scene.prefer_linear_streaming = frame_ctx.scene_state.point_cloud_prefer_linear_streaming;
                pc_request.scene.force_full_upload = frame_ctx.scene_state.point_cloud_force_full_upload;
            }

            // Vulkan-native path: skip CUDA staging, drive an external VkImage
            // straight through the same plumbing the VkSplat backend uses.
            auto try_vulkan = [&]() -> std::optional<VulkanFrameResult> {
                if (!context.vulkan_context) {
                    return std::nullopt;
                }
                if (!context.offscreen_capture && !context.preparing_import) {
                    if (!vksplat_viewport_renderer_) {
                        vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>(
                            VksplatViewportRenderer::DeferRenderStream{});
                    }
                    vksplat_viewport_renderer_->startBackgroundPrewarm(*context.vulkan_context);
                }
                if (!point_cloud_vulkan_renderer_) {
                    point_cloud_vulkan_renderer_ = std::make_unique<PointCloudVulkanRenderer>();
                }
                point_cloud_last_frame_serial_ = context.vulkan_context->lastFrameSubmitSerial() + 1;

                lfs::core::Tensor splat_positions;
                const lfs::core::Tensor* positions_ptr = nullptr;
                const lfs::core::Tensor* colors_ptr = nullptr;
                if (frame_settings.point_cloud_mode && has_visible_gaussian_model) {
                    constexpr float SH_C0 = 0.28209479177387814f;
                    const auto& sh0 = model->sh0_raw();
                    const void* sh0_key = sh0.is_valid() ? sh0.ptr<float>() : nullptr;
                    const std::size_t sh0_count =
                        sh0.is_valid() ? static_cast<std::size_t>(sh0.size(0)) : 0;
                    if (sh0_key != point_cloud_colors_cache_key_ ||
                        sh0_count != point_cloud_colors_cache_size_ ||
                        data_revision != point_cloud_colors_cache_revision_ ||
                        !point_cloud_colors_cache_.is_valid()) {
                        try {
                            point_cloud_colors_cache_ =
                                (sh0.slice(1, 0, 1).squeeze(1) * SH_C0 + 0.5f).clamp(0.0f, 1.0f);
                        } catch (const std::exception& e) {
                            LOG_ERROR("Point cloud color derivation failed: {}", e.what());
                            return std::nullopt;
                        }
                        point_cloud_colors_cache_key_ = sh0_key;
                        point_cloud_colors_cache_size_ = sh0_count;
                        point_cloud_colors_cache_revision_ = data_revision;
                    }
                    splat_positions = model->get_means();
                    positions_ptr = &splat_positions;
                    colors_ptr = &point_cloud_colors_cache_;
                } else {
                    positions_ptr = &frame_ctx.scene_state.point_cloud->means;
                    colors_ptr = &frame_ctx.scene_state.point_cloud->colors;
                }

                PointCloudVulkanRenderer::RenderRequest vk_req{};
                const glm::mat4 projection =
                    fillPointCloudVulkanRequest(vk_req, pc_request, frame_settings);
                const bool rendering_standalone_point_cloud =
                    !(frame_settings.point_cloud_mode && has_visible_gaussian_model);
                const std::uint64_t pc_content_revision =
                    pc_request.scene.data_revision != 0
                        ? pc_request.scene.data_revision
                    : (rendering_standalone_point_cloud &&
                       frame_ctx.scene_state.point_cloud &&
                       frame_ctx.scene_state.point_cloud->render_cache_revision != 0)
                        ? frame_ctx.scene_state.point_cloud->render_cache_revision
                        : data_revision;
                const std::uint64_t pc_positions_revision =
                    pc_request.scene.positions_revision != 0
                        ? pc_request.scene.positions_revision
                    : (rendering_standalone_point_cloud &&
                       frame_ctx.scene_state.point_cloud &&
                       frame_ctx.scene_state.point_cloud->effectivePositionsRevision() != 0)
                        ? frame_ctx.scene_state.point_cloud->effectivePositionsRevision()
                        : pc_content_revision;
                vk_req.positions = positions_ptr;
                vk_req.colors = colors_ptr;
                vk_req.positions_revision = pc_positions_revision;
                vk_req.colors_revision = pc_content_revision;
                vk_req.dirty_ranges = pc_request.scene.dirty_ranges;
                vk_req.prefer_linear_streaming =
                    pc_request.scene.prefer_linear_streaming ||
                    (rendering_standalone_point_cloud && frame_ctx.scene_state.point_cloud &&
                     frame_ctx.scene_state.point_cloud->prefer_linear_streaming);
                vk_req.force_full_upload = pc_request.scene.force_full_upload;
                if (frame_settings.point_cloud_mode && has_visible_gaussian_model &&
                    model->has_deleted_mask() && model->deleted_mask_matches_size()) {
                    vk_req.deleted_mask = &model->deleted();
                    // Content revision for the soft-delete mask itself (not the
                    // point-cloud positions revision). Stale wiring here caused
                    // silent cache reuse after densify/compact.
                    vk_req.deleted_mask_revision = model->deleted_mask_version();
                }
                vk_req.selection_revision = point_cloud_preview_selection_revision_.load(std::memory_order_relaxed);
                vk_req.preview_selection_revision = vk_req.selection_revision;

                LOG_TIMER("renderVulkanFrame.point_cloud_vulkan");
                auto render_result = point_cloud_vulkan_renderer_->render(
                    *context.vulkan_context, vk_req);
                if (!render_result) {
                    LOG_ERROR("Point cloud Vulkan render failed: {}", render_result.error());
                    // A failed resize has already destroyed the previous output images.
                    retireViewportOutput();
                    return std::nullopt;
                }

                cached_point_cloud_filters_ = {};
                if (vk_req.crop) {
                    cached_point_cloud_filters_.crop = CachedPointCloudFilters::CropBox{
                        .to_local = vk_req.crop->to_local,
                        .min = vk_req.crop->min,
                        .max = vk_req.crop->max,
                        .inverse = vk_req.crop->inverse,
                        .desaturate = vk_req.crop->desaturate};
                } else if (vk_req.crop_ellipsoid) {
                    cached_point_cloud_filters_.crop_ellipsoid = CachedPointCloudFilters::CropEllipsoid{
                        .to_local = vk_req.crop_ellipsoid->to_local,
                        .radii = vk_req.crop_ellipsoid->radii,
                        .inverse = vk_req.crop_ellipsoid->inverse,
                        .desaturate = vk_req.crop_ellipsoid->desaturate};
                } else if (vk_req.crop_polygon) {
                    cached_point_cloud_filters_.has_crop_polygon = true;
                    cached_point_cloud_filters_.crop_polygon_to_local = vk_req.crop_polygon->to_local;
                    cached_point_cloud_filters_.crop_polygon_vertices.assign(
                        vk_req.crop_polygon->vertices.begin(), vk_req.crop_polygon->vertices.end());
                    cached_point_cloud_filters_.crop_polygon_half_depth = vk_req.crop_polygon->half_depth;
                    cached_point_cloud_filters_.crop_polygon_inverse = vk_req.crop_polygon->inverse;
                    cached_point_cloud_filters_.crop_polygon_desaturate = vk_req.crop_polygon->desaturate;
                }
                if (vk_req.view_volume) {
                    cached_point_cloud_filters_.view_volume = CachedPointCloudFilters::ViewVolume{
                        .to_local = vk_req.view_volume->to_local,
                        .min = vk_req.view_volume->min,
                        .max = vk_req.view_volume->max,
                        .cull_outside = vk_req.view_volume->cull_outside};
                }

                render_lock.reset();
                vksplat_stale_frame_guard_.onSuccess();
                clearVulkanViewportImageState(render_result->size, render_result->flip_y);
                vulkan_external_viewport_image_ = render_result->image;
                vulkan_external_viewport_image_view_ = render_result->image_view;
                vulkan_external_viewport_image_layout_ = render_result->image_layout;
                vulkan_external_viewport_image_generation_ = render_result->generation;

                lfs::rendering::FrameMetadata metadata{};
                metadata.valid = true;
                metadata.flip_y = render_result->flip_y;
                viewport_artifact_service_.clearViewportOutput();
                viewport_artifact_service_.setLazyCapture(
                    [this]() -> std::shared_ptr<lfs::core::Tensor> {
                        if (!point_cloud_vulkan_renderer_ || !last_vulkan_context_) {
                            return {};
                        }
                        auto image = point_cloud_vulkan_renderer_->readOutputImage(
                            *last_vulkan_context_,
                            PointCloudVulkanRenderer::OutputSlot::Main);
                        if (!image) {
                            LOG_ERROR("Failed to capture point-cloud Vulkan viewport image: {}",
                                      image.error());
                            return {};
                        }
                        return std::move(*image);
                    },
                    metadata,
                    render_result->size);
                viewport_artifact_service_.setDepthSampler(
                    [this](const glm::ivec2 pixel,
                           const glm::ivec2 source_size,
                           const std::optional<SplitViewPanelId> panel,
                           const bool nonblocking) {
                        if (!point_cloud_vulkan_renderer_ || !last_vulkan_context_) {
                            return lfs::rendering::DepthSample::unavailable();
                        }
                        static_cast<void>(panel);
                        auto depth = point_cloud_vulkan_renderer_->sampleDepthAtPixel(
                            *last_vulkan_context_,
                            PointCloudVulkanRenderer::DepthSampleRequest(
                                pixel, source_size,
                                PointCloudVulkanRenderer::OutputSlot::Main,
                                nonblocking));
                        return depth ? *depth : lfs::rendering::DepthSample::unavailable();
                    });

                if (resize_result.completed) {
                    lfs::core::Tensor::trim_memory_pool();
                }
                queueCameraMetricsRefreshIfStale(scene_manager);
                viewport_interaction_context_.scene_manager = scene_manager;
                split_view_service_.updateInfo(FrameResources{});

                if (!frame_ctx.scene_state.meshes.empty() ||
                    environmentBackgroundEnabled(frame_settings, has_learned_skybox) ||
                    render_result->depth_image_view != VK_NULL_HANDLE) {
                    auto mesh_frame = populateMeshFrame(
                        frame_ctx, frame_settings, pending_split_view, environment_map_path, learned_skybox);
                    populate_split_mesh_panels(mesh_frame);
                    if (render_result->depth_image_view != VK_NULL_HANDLE) {
                        // Hardware depth attachment stores Vulkan-native NDC z; the
                        // depth-blit pass can use it directly without near/far conversion.
                        mesh_frame.depth_blit.external_image_view = render_result->depth_image_view;
                        mesh_frame.depth_blit.external_image_generation = render_result->depth_generation;
                        mesh_frame.depth_blit.depth_is_ndc = true;
                        mesh_frame.depth_blit.ndc_to_view_coeffs = {
                            projection[2][2], projection[3][2],
                            projection[2][3], projection[3][3]};
                        mesh_frame.depth_blit.flip_y = render_result->flip_y;
                        mesh_frame.depth_blit.orthographic = pc_request.frame_view.orthographic;
                    }
                    setVulkanMeshFrame(std::move(mesh_frame));
                } else {
                    clearVulkanMeshFrame();
                }

                vulkan_viewport_coordinate_size_ = current_size;
                commit_rendered_training_preview();
                return VulkanFrameResult{
                    .image = {},
                    .external_image = vulkan_external_viewport_image_,
                    .external_image_view = vulkan_external_viewport_image_view_,
                    .external_image_layout = vulkan_external_viewport_image_layout_,
                    .external_image_generation = vulkan_external_viewport_image_generation_,
                    .size = vulkan_viewport_image_size_,
                    .flip_y = vulkan_viewport_image_flip_y_,
                    .matches_viewport_extent = true,
                    .rendered = true};
            };
            if (auto vk_result = try_vulkan(); vk_result) {
                if (scene_manager && vk_result->matches_viewport_extent)
                    noteImportRenderFrame(scene_manager->getScene().renderGeneration(), render_error);
                return *vk_result;
            }

            if (!context.vulkan_context) {
                render_error = "Point-cloud viewer rendering requires an active Vulkan context";
            } else {
                render_error = "Point-cloud Vulkan render failed";
            }
        } else if (has_visible_gaussian_model && hasRenderableGaussians(model)) {
            auto request = buildViewportRenderRequest(frame_ctx, render_size);
            if (context.offscreen_capture)
                request.overlay = {};
            request.raster_backend =
                lfs::rendering::normalizeViewerRasterBackend(request.raster_backend, request.gut);
            request.gut = lfs::rendering::isGutBackend(request.raster_backend);
            // Scale the raster footprint from the export's reference pixels to render pixels.
            if (context.offscreen_capture)
                request.frame_view.rasterization_scale = offscreen_rasterization_scale;
            // HiGS preview may use a representative depth for a macro-tile batch.
            const bool depth_effect = (context.on_screen || context.offscreen_capture) &&
                                      cameraEffectsNeedDepth(frame_settings) &&
                                      viewportDepthOfFieldEligible(frame_settings, scene_manager);
            if (depth_effect) {
                request.fringe_depth_fallback = true;
                if (!request.gut) {
                    request.require_exact_depth = true;
                    request.exact_depth_sample_mask.clear();
                }
            }
            std::vector<std::uint32_t> lod_touched_chunks;
            if (lfs::rendering::isVkSplatBackend(request.raster_backend) &&
                context.vulkan_context &&
                !vksplat_viewport_renderer_) {
                vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
            }

            const bool has_lod_tree = model && model->lod_tree && model->lod_tree->has_tree();
            std::shared_ptr<const lfs::core::SplatData> offscreen_leaves;
            if (context.offscreen_capture) {
                offscreen_leaves = lodLeafRenderView(*model);
                if (offscreen_leaves)
                    model = offscreen_leaves.get();
            } else if (has_lod_tree) {
                // Debug colors stay on the GPU path: the selector emits
                // per-node levels alongside indices.
                const bool prefer_gpu_lod =
                    frame_settings.lod_enabled &&
                    lfs::rendering::isVkSplatBackend(request.raster_backend);
                const auto create_lod_controller = [this]() {
                    auto controller = std::make_unique<SparkLodController>();
                    controller->setReadyCallback([this] {
                        notifyAsyncLodResultsReady();
                    });
                    return controller;
                };
                if (!lod_controller_) {
                    lod_controller_ = create_lod_controller();
                }
                if (lod_controller_model_ != model) {
                    lod_controller_.reset();
                    lod_controller_ = create_lod_controller();
                    lod_controller_->attach(*model);
                    lod_controller_model_ = model;
                    lod_controller_needs_sync_traversal_ = true;
                    lod_controller_page_map_generation_ = 0;
                }
                // Spark-style quality scaler: the rendered cut targets
                // LOD Budget x Render Scale splats.
                const std::size_t effective_lod_budget = std::max<std::size_t>(
                    1,
                    static_cast<std::size_t>(
                        std::llround(static_cast<double>(frame_settings.lod_max_splats) *
                                     std::max(frame_settings.lod_render_scale, 0.1f))));
                if (vksplat_viewport_renderer_) {
                    // Bounded page pool only matters while a LoD cut is rendered;
                    // with LoD off the full-quality reference needs every page.
                    std::size_t pool_budget_splats = 0;
                    if (frame_settings.lod_enabled) {
                        constexpr std::size_t kAutoPoolFactor = 4;
                        const std::size_t floor_splats =
                            2 * effective_lod_budget + lfs::core::SplatLodTree::kChunkSplats;
                        pool_budget_splats =
                            frame_settings.lod_page_pool_splats > 0
                                ? frame_settings.lod_page_pool_splats
                                : kAutoPoolFactor * effective_lod_budget;
                        if (pool_budget_splats < floor_splats) {
                            static std::size_t last_warned_budget = 0;
                            if (last_warned_budget != pool_budget_splats) {
                                last_warned_budget = pool_budget_splats;
                                LOG_WARN("LOD page pool budget {} below working-set floor {}; clamping",
                                         pool_budget_splats,
                                         floor_splats);
                            }
                            pool_budget_splats = floor_splats;
                        }
                    }
                    vksplat_viewport_renderer_->setLodPagePoolBudget(pool_budget_splats);
                    vksplat_viewport_renderer_->setLodPoolVramFraction(frame_settings.lod_pool_vram_fraction);
                    vksplat_viewport_renderer_->setLodFadeFrames(
                        static_cast<std::uint32_t>(std::max(frame_settings.lod_fade_frames, 0)));
                    if (auto page_snapshot = vksplat_viewport_renderer_->ensureLodPageCacheSnapshot(*model);
                        page_snapshot &&
                        page_snapshot->generation != lod_controller_page_map_generation_) {
                        lod_controller_->applyPageMaps(page_snapshot->page_to_chunk,
                                                       page_snapshot->chunk_to_page,
                                                       !prefer_gpu_lod);
                        lod_controller_page_map_generation_ = page_snapshot->generation;
                        notifyAsyncLodResultsReady();
                    }
                }

                std::optional<lfs::rendering::GaussianLodGpuTraversalState> lod_gpu_traversal;
                if (frame_settings.lod_enabled) {
                    SparkLodController::LodParameters params;
                    params.max_splats = effective_lod_budget;
                    params.lod_render_scale = frame_settings.lod_render_scale;
                    params.behind_camera_penalty = frame_settings.lod_behind_camera_penalty;
                    params.cone_foveation = frame_settings.lod_cone_foveation;
                    params.cone_inner_degrees = frame_settings.lod_cone_inner_degrees;
                    params.cone_outer_degrees = frame_settings.lod_cone_outer_degrees;
                    const LodObjectFrame lod_frame = makeLodObjectFrame(request.frame_view, request.scene);
                    params.object_scale = lod_frame.object_scale;

                    // Compute pixel_scale_limit dynamically from camera FOV and viewport size,
                    // matching Spark's runtime computation.
                    {
                        const auto& fv = request.frame_view;
                        if (fv.orthographic) {
                            // A node of world radius r covers r * ortho_scale pixels at any
                            // depth, so it refines while r > 1 / ortho_scale: zooming in
                            // lowers the limit and adds detail.
                            const float ortho_scale = lfs::rendering::sanitizeRasterOrthoScale(fv.ortho_scale);
                            params.pixel_scale_limit = 1.0f / ortho_scale;
                            params.ortho_half_width = static_cast<float>(fv.size.x) / (2.0f * ortho_scale);
                            params.ortho_half_height = static_cast<float>(fv.size.y) / (2.0f * ortho_scale);
                        } else {
                            float vfov = lfs::rendering::focalLengthToVFov(fv.focal_length_mm);
                            float half_tan_fov = std::tan(glm::radians(vfov) * 0.5f);
                            params.pixel_scale_limit = (2.0f * half_tan_fov) / static_cast<float>(fv.size.y);
                            params.viewport_half_tan_y = half_tan_fov;
                            params.viewport_half_tan_x =
                                half_tan_fov * (static_cast<float>(fv.size.x) / static_cast<float>(fv.size.y));
                        }
                        // Spark multiplies each node's pixel scale by lod_scale
                        // (bigger scale = finer cut); dividing the stop limit is
                        // equivalent.
                        params.pixel_scale_limit /= std::max(params.lod_render_scale, 0.1f);
                        params.orthographic = fv.orthographic;
                    }

                    if (lod_controller_needs_sync_traversal_) {
                        // One-time sync traversal even in GPU mode: gives the
                        // renderer a valid static fallback cut for failure-mode
                        // frames before the GPU selector has produced output.
                        LOG_TIMER("lod_controller.update_sync");
                        lod_controller_->update(lod_frame.object_to_view, params);
                        lod_controller_needs_sync_traversal_ = false;
                    } else if (!prefer_gpu_lod) {
                        {
                            LOG_TIMER("lod_controller.swap_async_results");
                            lod_controller_->swapAsyncResults(true, true, true);
                        }
                        LOG_TIMER("lod_controller.update_async_request");
                        lod_controller_->updateAsync(lod_frame.object_to_view, params);
                    }
                    if (prefer_gpu_lod) {
                        lod_gpu_traversal = makeLodGpuTraversalState(
                            lod_frame,
                            params,
                            model->lod_tree ? model->lod_tree->total_nodes() : 0u);
                        if (lod_gpu_traversal->node_count > 0) {
                            const auto budget_capacity = static_cast<std::size_t>(
                                std::ceil(static_cast<double>(effective_lod_budget) *
                                          kGpuLodRenderCapacityOverhead));
                            // Out-of-core RAD models keep only a coarse prefix in
                            // model->size(); the GPU cut selects logical tree nodes.
                            const std::size_t capacity_limit = std::max<std::size_t>(
                                model->size(),
                                model->lod_tree ? model->lod_tree->total_nodes() : 0u);
                            lod_gpu_traversal->output_capacity =
                                std::clamp<std::size_t>(budget_capacity, 1u, capacity_limit);
                            request.lod_gpu_traversal = *lod_gpu_traversal;
                        }
                    }
                } else {
                    lod_controller_->activateFullQualityReference();
                }

                lod_controller_->advanceTransition();
                const bool lod_transition_active = lod_controller_->transitionActive();
                if (lod_transition_active) {
                    notifyAsyncLodResultsReady();
                }
                const auto& selected = frame_settings.lod_enabled
                                           ? lod_controller_->selectedIndices()
                                           : lod_controller_->fullQualityIndices();
                if (!selected.empty()) {
                    request.lod_indices = selected.data();
                    if (frame_settings.lod_enabled && lod_transition_active) {
                        const auto& weights = lod_controller_->selectedWeights();
                        if (weights.size() == selected.size()) {
                            request.lod_weights = weights.data();
                        }
                    }
                    if (lod_controller_->pageMappingActive()) {
                        const auto& logical = frame_settings.lod_enabled
                                                  ? lod_controller_->selectedLogicalIndices()
                                                  : lod_controller_->fullQualityLogicalIndices();
                        if (logical.size() == selected.size()) {
                            request.lod_logical_indices = logical.data();
                        }
                    }
                    if (frame_settings.lod_debug_colors) {
                        const auto& levels = frame_settings.lod_enabled
                                                 ? lod_controller_->selectedLevels()
                                                 : lod_controller_->fullQualityLevels();
                        if (levels.size() == selected.size()) {
                            request.lod_levels = levels.data();
                        }
                    }
                    request.lod_count = selected.size();
                    request.lod_selection_hash = lod_controller_->selectionHash();
                    request.lod_generation = lod_controller_->statsGeneration();
                    if (!prefer_gpu_lod) {
                        // GPU mode derives prefetch priorities from the
                        // selector's chunk-touch readback instead. Passing
                        // lod_gpu_traversal here would activate GPU selection
                        // in the renderer and override the CPU cut (breaking
                        // debug colors), so the CPU path sends indices only.
                        lod_touched_chunks = lod_controller_->touchedChunks();
                        request.lod_touched_chunks = lod_touched_chunks.data();
                        request.lod_touched_chunk_count = lod_touched_chunks.size();
                    }
                }
                request.lod_debug_mode = frame_settings.lod_debug_colors;
            } else {
                lod_controller_.reset();
                lod_controller_model_ = nullptr;
                lod_controller_needs_sync_traversal_ = false;
                lod_controller_page_map_generation_ = 0;
            }

            if (lfs::rendering::isVkSplatBackend(request.raster_backend)) {
                if (!context.vulkan_context) {
                    render_error = "VkSplat backend requires an active Vulkan context";
                } else {
                    if (!vksplat_viewport_renderer_) {
                        vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
                    }
                    const auto output_slot = context.offscreen_capture
                                                 ? VksplatViewportRenderer::OutputSlot::Preview
                                                 : VksplatViewportRenderer::OutputSlot::Main;
                    const auto publish_vksplat_result = [&](const VksplatViewportRenderer::RenderResult& render_result) -> VulkanFrameResult {
                        if (!context.offscreen_capture) {
                            commit_rendered_training_preview();
                            vksplat_stale_frame_guard_.onSuccess();
                        }
                        render_lock.reset();
                        if (!context.offscreen_capture) {
                            note_lod_page_generation(render_result.lod_page_generation);
                            note_vksplat_render_progress(render_result);
                        }
                        const bool transparent_viewer_compositing =
                            environmentBackgroundUsesTransparentViewerCompositing(frame_settings, has_learned_skybox);
                        lfs::rendering::FrameMetadata metadata{};
                        metadata.valid = true;
                        metadata.flip_y = render_result.flip_y;

                        bool sky_composited = false;
                        const auto publish_mesh_frame_for_vksplat = [&](VkImageView color_view, std::uint64_t color_generation) {
                            // VkSplat returns before the shared mesh-frame setup below.
                            // Republish here so overlays and mesh/environment passes see
                            // the current camera and splat depth view.
                            const bool publish_mesh_frame =
                                !frame_ctx.scene_state.meshes.empty() ||
                                environmentBackgroundEnabled(frame_settings, has_learned_skybox) ||
                                render_result.depth_image_view != VK_NULL_HANDLE;
                            if (publish_mesh_frame) {
                                auto mesh_frame = populateMeshFrame(
                                    frame_ctx, frame_settings, pending_split_view, environment_map_path,
                                    learned_skybox);
                                if (sky_composited)
                                    mesh_frame.environment.enabled = false;
                                populate_split_mesh_panels(mesh_frame);
                                if (render_result.depth_image_view != VK_NULL_HANDLE) {
                                    if (request.gut || render_result.full_exact_depth) {
                                        mesh_frame.dof_color_view = color_view;
                                        mesh_frame.dof_color_generation = color_generation;
                                    }
                                    mesh_frame.depth_blit.external_image_view = render_result.depth_image_view;
                                    mesh_frame.depth_blit.external_image_generation = render_result.depth_generation;
                                    mesh_frame.depth_blit.depth_is_ndc = false;
                                    mesh_frame.depth_blit.flip_y = render_result.flip_y;
                                    setLinearDepthBlitProjection(mesh_frame.depth_blit,
                                                                 request.frame_view.orthographic,
                                                                 request.frame_view.near_plane,
                                                                 request.frame_view.far_plane);
                                    const glm::ivec2 depth_valid = render_result.size;
                                    const glm::ivec2 depth_alloc =
                                        render_result.alloc_size.x > 0 && render_result.alloc_size.y > 0
                                            ? render_result.alloc_size
                                            : depth_valid;
                                    mesh_frame.depth_blit.uv_scale = outputUvScale(depth_valid, depth_alloc);
                                    mesh_frame.depth_blit.uv_clamp_max =
                                        outputUvClampMax(depth_valid, depth_alloc);
                                }
                                if (context.offscreen_mesh_frame)
                                    *context.offscreen_mesh_frame = std::move(mesh_frame);
                                else
                                    setVulkanMeshFrame(std::move(mesh_frame));
                            } else if (!context.offscreen_capture) {
                                clearVulkanMeshFrame();
                            }
                        };

                        const lfs::rendering::FrameView capture_frame_view = request.frame_view;
                        const bool use_skybox_capture =
                            transparent_viewer_compositing &&
                            frame_settings.environment_mode == EnvironmentBackgroundMode::Skysphere &&
                            has_learned_skybox;
                        const glm::mat3 capture_skybox_world_to_data = skyboxWorldToData(frame_ctx.scene_state);
                        const auto make_capture_composite_request =
                            [&]() -> lfs::rendering::VideoCompositeFrameRequest {
                            return {
                                .viewport =
                                    {.rotation = capture_frame_view.rotation,
                                     .translation = capture_frame_view.translation,
                                     .size = capture_frame_view.size,
                                     .focal_length_mm = capture_frame_view.focal_length_mm,
                                     .orthographic = capture_frame_view.orthographic,
                                     .ortho_scale = capture_frame_view.ortho_scale},
                                .frame_view = capture_frame_view,
                                .background_color = frame_settings.background_color,
                                .environment =
                                    {.enabled = transparent_viewer_compositing,
                                     .map_path = (transparent_viewer_compositing && !use_skybox_capture)
                                                     ? lfs::core::utf8_to_path(frame_settings.environment_map_path)
                                                     : std::filesystem::path{},
                                     .skybox_sh = use_skybox_capture ? learned_skybox : nullptr,
                                     .skybox_world_to_data = capture_skybox_world_to_data,
                                     .exposure = frame_settings.environment_exposure,
                                     .rotation_degrees = frame_settings.environment_rotation_degrees,
                                     .equirectangular = frame_settings.equirectangular},
                            };
                        };

                        if (frame_settings.apply_appearance_correction) {
                            auto image = transparent_viewer_compositing
                                             ? vksplat_viewport_renderer_->readOutputImageRgba(
                                                   *context.vulkan_context, output_slot)
                                             : vksplat_viewport_renderer_->readOutputImage(
                                                   *context.vulkan_context, output_slot);
                            if (image && *image) {
                                // CUDA composites straight RGBA to opaque float RGB. Apply the nonlinear ISP
                                // once to that image, then skip the later environment and capture blends.
                                auto ppisp_input = transparent_viewer_compositing
                                                       ? unpremultiplyRgbaToStraight(*image)
                                                       : std::move(*image);
                                if (use_skybox_capture && ppisp_input) {
                                    const auto env = makeEnvironmentParams(capture_frame_view, frame_settings,
                                                                           environment_map_path, learned_skybox,
                                                                           capture_skybox_world_to_data);
                                    const lfs::rendering::EnvironmentCompositeBandParams params{
                                        .camera_rotation = capture_frame_view.rotation,
                                        .full_size = render_result.size,
                                        .focal_x = env.intrinsics.x,
                                        .focal_y = env.intrinsics.y,
                                        .center_x = env.intrinsics.z,
                                        .center_y = env.intrinsics.w,
                                        .equirectangular_view = env.equirectangular_view,
                                        .orthographic = env.orthographic,
                                        .exposure = env.exposure,
                                        .rotation_degrees = frame_settings.environment_rotation_degrees,
                                        .skybox_world_to_data = capture_skybox_world_to_data};
                                    if (auto rgb = lfs::rendering::compositeSkyboxOverRgbaFloat(
                                            *learned_skybox, params, *ppisp_input, render_result.flip_y)) {
                                        ppisp_input = std::make_shared<lfs::core::Tensor>(std::move(*rgb));
                                        sky_composited = true;
                                    } else {
                                        LOG_WARN("Viewport skysphere composite failed: {}", rgb.error());
                                    }
                                }
                                auto corrected_straight = applyViewportAppearanceCorrection(
                                    std::move(ppisp_input),
                                    scene_manager,
                                    frame_settings,
                                    frame_ctx.current_camera_id);
                                auto corrected_viewport =
                                    (transparent_viewer_compositing && !sky_composited && corrected_straight && corrected_straight->is_valid())
                                        ? premultiplyRgba(corrected_straight)
                                        : corrected_straight;
                                auto corrected_image = ensure_cuda_viewport_image(
                                    std::move(corrected_viewport),
                                    "VkSplat viewport PPISP correction");
                                if (corrected_image && corrected_image->is_valid()) {
                                    if (context.offscreen_capture) {
                                        publish_mesh_frame_for_vksplat(VK_NULL_HANDLE, render_result.generation);
                                        return {.image = std::move(corrected_image),
                                                .image_generation = render_result.generation,
                                                .size = render_result.size,
                                                .flip_y = render_result.flip_y,
                                                .matches_viewport_extent = true,
                                                .rendered = true};
                                    }
                                    vulkan_viewport_image_ = corrected_image;
                                    ++vulkan_viewport_image_generation_;
                                    if (vulkan_viewport_image_generation_ == 0) {
                                        ++vulkan_viewport_image_generation_;
                                    }
                                    vulkan_external_viewport_image_ = VK_NULL_HANDLE;
                                    vulkan_external_viewport_image_view_ = VK_NULL_HANDLE;
                                    vulkan_external_viewport_image_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
                                    vulkan_external_viewport_image_generation_ = 0;
                                    vulkan_viewport_image_size_ = render_result.size;
                                    vulkan_viewport_image_alloc_size_ = render_result.size;
                                    vulkan_viewport_image_flip_y_ = render_result.flip_y;
                                    viewport_artifact_service_.updateFromImageOutput(
                                        corrected_image, metadata, render_result.size, true);
                                    if (transparent_viewer_compositing && !sky_composited) {
                                        const auto capture_composite_request = make_capture_composite_request();
                                        viewport_artifact_service_.setLazyCaptureForCurrentOutput(
                                            [this,
                                             capture_composite_request,
                                             metadata,
                                             render_size = render_result.size,
                                             corrected_capture_image = std::move(corrected_straight)]()
                                                -> std::shared_ptr<lfs::core::Tensor> {
                                                auto* const engine = getRenderingEngine();
                                                if (!engine) {
                                                    LOG_ERROR("Failed to composite VkSplat viewport capture: rendering engine unavailable");
                                                    return {};
                                                }
                                                auto materialized = engine->materializeGpuFrame(
                                                    corrected_capture_image,
                                                    metadata,
                                                    render_size);
                                                if (!materialized || !materialized->valid()) {
                                                    LOG_ERROR("Failed to materialize corrected VkSplat viewport capture for environment composite: {}",
                                                              materialized ? "invalid frame" : materialized.error());
                                                    return {};
                                                }
                                                auto composited = engine->renderVideoCompositeFrame(
                                                    *materialized,
                                                    capture_composite_request);
                                                if (!composited) {
                                                    LOG_ERROR("Failed to composite environment into corrected VkSplat viewport capture: {}",
                                                              composited.error());
                                                    // Match the viewport's black background when the environment cannot load.
                                                    // Never expose straight-alpha RGB as an opaque capture.
                                                    auto fallback_request = capture_composite_request;
                                                    fallback_request.environment.enabled = false;
                                                    fallback_request.environment.skybox_sh.reset();
                                                    fallback_request.environment.map_path.clear();
                                                    fallback_request.background_color = glm::vec3(0.0f);
                                                    composited = engine->renderVideoCompositeFrame(*materialized, fallback_request);
                                                    if (!composited) {
                                                        return {};
                                                    }
                                                }
                                                return makeViewportCaptureImageHwc(std::move(*composited));
                                            },
                                            metadata,
                                            render_result.size);
                                    }

                                    if (resize_result.completed) {
                                        lfs::core::Tensor::trim_memory_pool();
                                    }
                                    queueCameraMetricsRefreshIfStale(scene_manager);
                                    viewport_interaction_context_.scene_manager = scene_manager;
                                    split_view_service_.updateInfo(FrameResources{});
                                    publish_mesh_frame_for_vksplat(VK_NULL_HANDLE, vulkan_viewport_image_generation_);
                                    release_inactive_split_outputs();
                                    release_inactive_point_cloud();

                                    vulkan_viewport_coordinate_size_ = current_size;
                                    return {.image = vulkan_viewport_image_,
                                            .image_generation = vulkan_viewport_image_generation_,
                                            .size = vulkan_viewport_image_size_,
                                            .flip_y = vulkan_viewport_image_flip_y_,
                                            .matches_viewport_extent = true,
                                            .rendered = true};
                                }
                                LOG_WARN("VkSplat PPISP correction produced no valid viewport image; falling back to uncorrected external image");
                            } else {
                                LOG_WARN("VkSplat PPISP readback failed: {}",
                                         image ? "missing image payload" : image.error());
                            }
                        }

                        if (context.offscreen_capture) {
                            publish_mesh_frame_for_vksplat(render_result.image_view, render_result.generation);
                            return {.external_image = render_result.image,
                                    .external_image_view = render_result.image_view,
                                    .external_image_layout = render_result.image_layout,
                                    .external_image_generation = render_result.generation,
                                    .completion_semaphore = render_result.completion_semaphore,
                                    .completion_value = render_result.completion_value,
                                    .size = render_result.size,
                                    .alloc_size = render_result.alloc_size,
                                    .flip_y = render_result.flip_y,
                                    .matches_viewport_extent = true,
                                    .rendered = true};
                        }
                        clearVulkanViewportImageState(render_result.size,
                                                      render_result.flip_y,
                                                      render_result.alloc_size);
                        vulkan_external_viewport_image_ = render_result.image;
                        vulkan_external_viewport_image_view_ = render_result.image_view;
                        vulkan_external_viewport_image_layout_ = render_result.image_layout;
                        vulkan_external_viewport_image_generation_ = render_result.generation;
                        const auto capture_composite_request = make_capture_composite_request();
                        viewport_artifact_service_.setLazyCapture(
                            [this, transparent_viewer_compositing, capture_composite_request, metadata, render_size = render_result.size]()
                                -> std::shared_ptr<lfs::core::Tensor> {
                                if (!vksplat_viewport_renderer_ || !last_vulkan_context_) {
                                    return {};
                                }
                                auto image = transparent_viewer_compositing
                                                 ? vksplat_viewport_renderer_->readOutputImageRgba(
                                                       *last_vulkan_context_,
                                                       VksplatViewportRenderer::OutputSlot::Main)
                                                 : vksplat_viewport_renderer_->readOutputImage(
                                                       *last_vulkan_context_,
                                                       VksplatViewportRenderer::OutputSlot::Main);
                                if (!image) {
                                    LOG_ERROR("Failed to capture VkSplat viewport image: {}", image.error());
                                    return {};
                                }
                                if (transparent_viewer_compositing) {
                                    auto* const engine = getRenderingEngine();
                                    if (!engine) {
                                        LOG_ERROR("Failed to composite VkSplat viewport capture: rendering engine unavailable");
                                        return {};
                                    }
                                    // OutputSlot::Main stores premultiplied RGBA on GPU; convert once to straight alpha
                                    // before passing to straight-alpha renderVideoCompositeFrame.
                                    auto frame_image = unpremultiplyRgbaToStraight(*image);
                                    auto materialized = engine->materializeGpuFrame(
                                        frame_image,
                                        metadata,
                                        render_size);
                                    if (!materialized || !materialized->valid()) {
                                        LOG_ERROR("Failed to materialize VkSplat viewport capture for environment composite: {}",
                                                  materialized ? "invalid frame" : materialized.error());
                                        return {};
                                    }
                                    auto composited = engine->renderVideoCompositeFrame(
                                        *materialized,
                                        capture_composite_request);
                                    if (!composited) {
                                        LOG_ERROR("Failed to composite environment into VkSplat viewport capture: {}",
                                                  composited.error());
                                        // Match the viewport's black background when the environment cannot load.
                                        // Never expose straight-alpha RGB as an opaque capture.
                                        auto fallback_request = capture_composite_request;
                                        fallback_request.environment.enabled = false;
                                        fallback_request.environment.skybox_sh.reset();
                                        fallback_request.environment.map_path.clear();
                                        fallback_request.background_color = glm::vec3(0.0f);
                                        composited = engine->renderVideoCompositeFrame(*materialized, fallback_request);
                                        if (!composited) {
                                            return {};
                                        }
                                    }
                                    return makeViewportCaptureImageHwc(std::move(*composited));
                                }
                                return std::move(*image);
                            },
                            metadata,
                            render_result.size);

                        if (resize_result.completed) {
                            lfs::core::Tensor::trim_memory_pool();
                        }
                        queueCameraMetricsRefreshIfStale(scene_manager);
                        viewport_interaction_context_.scene_manager = scene_manager;
                        split_view_service_.updateInfo(FrameResources{});

                        publish_mesh_frame_for_vksplat(render_result.image_view, render_result.generation);
                        release_inactive_split_outputs();
                        release_inactive_point_cloud();

                        vulkan_viewport_coordinate_size_ = current_size;
                        return {.image = {},
                                .external_image = vulkan_external_viewport_image_,
                                .external_image_view = vulkan_external_viewport_image_view_,
                                .external_image_layout = vulkan_external_viewport_image_layout_,
                                .external_image_generation = vulkan_external_viewport_image_generation_,
                                .completion_semaphore = render_result.completion_semaphore,
                                .completion_value = render_result.completion_value,
                                .size = vulkan_viewport_image_size_,
                                .alloc_size = vulkan_viewport_image_alloc_size_,
                                .flip_y = vulkan_viewport_image_flip_y_,
                                .matches_viewport_extent = true,
                                .rendered = true};
                    };

                    const DirtyMask non_overlay_dirty = frame_dirty & ~DirtyFlag::SELECTION;
                    const bool can_rerender_selection_overlay =
                        request.transparency_mode == lfs::rendering::GaussianTransparencyMode::AlphaBlend &&
                        // Object contour membership is classified during projection.
                        // Reusing its flags after a tree selection change retains
                        // the previous object's contour, including on deselection.
                        !request.overlay.markers.show_object_outline && !last_vksplat_object_outline_ &&
                        isolation_revision == last_vksplat_isolation_revision_ &&
                        (frame_dirty & DirtyFlag::SELECTION) != 0 &&
                        (frame_dirty == DirtyFlag::SELECTION ||
                         (is_training && (non_overlay_dirty & ~DirtyFlag::SPLATS) == 0)) &&
                        vulkan_external_viewport_image_ != VK_NULL_HANDLE &&
                        vulkan_viewport_image_size_ == render_size &&
                        !split_view_service_.isActive(frame_settings);
                    if (can_rerender_selection_overlay) {
                        LOG_TIMER("vksplat.selection_overlay");
                        std::expected<VksplatViewportRenderer::RenderResult, std::string> overlay_result =
                            std::unexpected("VkSplat selection overlay was not executed");
                        try {
                            overlay_result = vksplat_viewport_renderer_->rerenderSelectionOverlay(
                                *context.vulkan_context,
                                *model,
                                request,
                                VksplatViewportRenderer::OutputSlot::Main,
                                synchronize_vksplat_input_upload);
                        } catch (const std::exception& e) {
                            overlay_result = std::unexpected(
                                std::format("VkSplat selection overlay threw: {}", e.what()));
                            lfs::core::Tensor::trim_memory_pool();
                        }
                        if (overlay_result) {
                            if (is_training && non_overlay_dirty != 0) {
                                dirty_mask_.fetch_or(non_overlay_dirty, std::memory_order_relaxed);
                            }
                            return publish_vksplat_result(*overlay_result);
                        }
                        LOG_DEBUG("VkSplat selection overlay fast path unavailable: {}",
                                  overlay_result.error());
                    }

                    const bool force_input_upload = (frame_dirty & DirtyFlag::SPLATS) != 0;
                    LOG_TIMER("vksplat.render");
                    std::expected<VksplatViewportRenderer::RenderResult, std::string> render_result =
                        std::unexpected("VkSplat render was not executed");
                    try {
                        render_result = vksplat_viewport_renderer_->render(
                            *context.vulkan_context,
                            *model,
                            request,
                            force_input_upload,
                            output_slot,
                            synchronize_vksplat_input_upload);
                    } catch (const std::exception& e) {
                        render_result = std::unexpected(std::format("VkSplat render threw: {}", e.what()));
                        lfs::core::Tensor::trim_memory_pool();
                    }
                    if (context.offscreen_capture) {
                        if (!render_result)
                            throw std::runtime_error(render_result.error());
                        return publish_vksplat_result(*render_result);
                    }
                    if (render_result) {
                        last_vksplat_object_outline_ = request.overlay.markers.show_object_outline;
                        last_vksplat_isolation_revision_ = isolation_revision;
                        noteImportRenderFrame(scene_manager->getScene().renderGeneration(), render_error);
                        last_logged_vksplat_render_error_.clear();
                        return publish_vksplat_result(*render_result);
                    }
                    const bool shared_scratch_retryable =
                        isRetryableSharedScratchUnavailable(render_result.error());
                    if (synchronize_vksplat_input_upload &&
                        has_cached_viewport_output &&
                        shared_scratch_retryable) {
                        noteTrainingPreviewDeferred(frame_dirty);
                        const DirtyMask retry_dirty = vksplatSharedScratchRetryDirty(frame_dirty);
                        queueSharedScratchRetry(retry_dirty);
                        const bool cached_size_matches = vulkan_viewport_image_size_ == render_size;
                        if (vksplat_viewport_resize || !cached_size_matches) {
                            LOG_DEBUG("{} ({}); skipping cached viewport image, retry_dirty=0x{:x}, vksplat_resize={}, cached_size={}x{}, render_size={}x{}",
                                      "VkSplat shared scratch unavailable",
                                      render_result.error(),
                                      retry_dirty,
                                      vksplat_viewport_resize,
                                      vulkan_viewport_image_size_.x,
                                      vulkan_viewport_image_size_.y,
                                      render_size.x,
                                      render_size.y);
                            render_lock.reset();
                            return {.deferred = true};
                        }
                        LOG_DEBUG("{} ({}); returning cached viewport image, retry_dirty=0x{:x}",
                                  "VkSplat shared scratch unavailable",
                                  render_result.error(),
                                  retry_dirty);
                        defer_shared_scratch(render_result.error());
                        render_lock.reset();
                        return cached_frame_result(true);
                    }
                    render_error = render_result.error();
                }
            } else {
                render_error = "Gaussian viewer rendering requires a VkSplat backend";
            }
        } else if (has_visible_gaussian_model && render_error.empty()) {
            // Node comparison intentionally leaves FrameContext.model empty and
            // renders the two owned node models into dedicated output slots.
            // If panel preparation fails, never fall through to the full-frame
            // renderer and dereference that absent aggregate model.
            render_error = "No full-frame Gaussian model is available for rendering";
        }

        if (context.offscreen_capture) {
            if (!render_error.empty() || !context.offscreen_mesh_frame)
                return {};
            if (rendered_image)
                return {.offscreen_unsupported = true};
            *context.offscreen_mesh_frame = populateMeshFrame(
                frame_ctx, frame_settings, pending_split_view, environment_map_path, learned_skybox);
            return {.size = render_size, .matches_viewport_extent = true, .rendered = true};
        }

        if (rendered_image && !rendered_image_contains_ground_truth) {
            rendered_image = applyViewportAppearanceCorrection(
                std::move(rendered_image),
                scene_manager,
                frame_settings,
                frame_ctx.current_camera_id);
        }

        if (frame_ctx.scene_state.meshes.empty()) {
            clearVulkanMeshFrame();
        }

        const bool has_rendered_depth =
            (rendered_image || pending_split_view.enabled) &&
            rendered_metadata.depth_panel_count > 0 &&
            ((rendered_metadata.depth_panels[0].depth && rendered_metadata.depth_panels[0].depth->is_valid()) ||
             (rendered_metadata.depth_panel_count > 1 &&
              rendered_metadata.depth_panels[1].depth && rendered_metadata.depth_panels[1].depth->is_valid()));
        const bool publish_gpu_pass =
            (rendered_image || render_error.empty() || pending_split_view.enabled) &&
            (environmentBackgroundEnabled(frame_settings, has_learned_skybox) ||
             !frame_ctx.scene_state.meshes.empty() ||
             pending_split_view.enabled ||
             has_rendered_depth);
        if (publish_gpu_pass) {
            VulkanMeshFrame gpu_mesh_frame = populateMeshFrame(
                frame_ctx, frame_settings, pending_split_view, environment_map_path, learned_skybox);
            gpu_mesh_frame.gt_camera = rendered_gt_camera;
            populate_split_mesh_panels(gpu_mesh_frame);

            // Splat depth -> mesh-pass z-test sources. Independent split views
            // retain one depth tensor per panel and need both before mesh drawing.
            if ((rendered_image || pending_split_view.enabled) && rendered_metadata.depth_panel_count > 0) {
                const auto populate_depth = [&](lfs::vis::VulkanDepthBlitParams& target,
                                                const lfs::rendering::FramePanelMetadata& panel_meta) {
                    if (!panel_meta.depth || !panel_meta.depth->is_valid()) {
                        return;
                    }
                    target.depth = panel_meta.depth;
                    target.depth_is_ndc = panel_meta.depth_is_ndc;
                    // Depth and color tensors share storage orientation; the viewport
                    // pass already flips the screen quad's UVs for the color image.
                    target.flip_y = false;
                    setLinearDepthBlitProjection(target, panel_meta.orthographic,
                                                 panel_meta.near_plane, panel_meta.far_plane);
                };
                if (rendered_metadata.depth_panels[0].depth &&
                    rendered_metadata.depth_panels[0].depth->is_valid()) {
                    populate_depth(gpu_mesh_frame.depth_blit, rendered_metadata.depth_panels[0]);
                } else if (rendered_metadata.depth_panel_count > 1 &&
                           rendered_metadata.depth_panels[1].depth &&
                           rendered_metadata.depth_panels[1].depth->is_valid()) {
                    populate_depth(gpu_mesh_frame.depth_blit, rendered_metadata.depth_panels[1]);
                }
                for (std::size_t panel = 0;
                     panel < std::min<std::size_t>(rendered_metadata.depth_panel_count,
                                                   gpu_mesh_frame.split_view.enabled ? 2 : 1);
                     ++panel) {
                    auto& target = panel == 0 ? gpu_mesh_frame.split_view.left.depth_blit
                                              : gpu_mesh_frame.split_view.right.depth_blit;
                    populate_depth(target, rendered_metadata.depth_panels[panel]);
                }
            }

            setVulkanMeshFrame(std::move(gpu_mesh_frame));
        }
        render_lock.reset();

        if (!rendered_image && publish_gpu_pass) {
            vksplat_stale_frame_guard_.onSuccess();
            clearVulkanViewportImageState(render_size, false);
            FrameResources split_info_resources;
            if (rendered_split_info) {
                split_info_resources.split_view_executed = true;
                split_info_resources.split_info = *rendered_split_info;
            }
            split_view_service_.updateInfo(split_info_resources);

            if (pending_split_view.enabled) {
                viewport_artifact_service_.setLazyCapture(
                    [this, params = pending_split_view, current_size]()
                        -> std::shared_ptr<lfs::core::Tensor> {
                        VulkanSplitViewParams capture_params = params;
                        {
                            std::lock_guard lock(vulkan_mesh_frame_mutex_);
                            if (vulkan_mesh_frame_.split_view.enabled) {
                                capture_params = vulkan_mesh_frame_.split_view;
                            }
                        }
                        const auto read_panel = [this](const VksplatViewportRenderer::OutputSlot slot, const bool transparent_background)
                            -> std::shared_ptr<lfs::core::Tensor> {
                            if (!vksplat_viewport_renderer_ || !last_vulkan_context_) {
                                return {};
                            }
                            auto image = transparent_background
                                             ? vksplat_viewport_renderer_->readOutputImageRgba(*last_vulkan_context_, slot)
                                             : vksplat_viewport_renderer_->readOutputImage(*last_vulkan_context_, slot);
                            if (!image) {
                                LOG_ERROR("Failed to capture VkSplat split-view panel: {}", image.error());
                                return {};
                            }
                            if (transparent_background && *image && (*image)->is_valid() && (*image)->ndim() == 3) {
                                // SplitLeft/SplitRight store premultiplied RGBA (Float32 HWC) on GPU;
                                // convert once to straight alpha before straight-alpha composeSplitViewCpu.
                                return unpremultiplyRgbaToStraight(*image);
                            }
                            return std::move(*image);
                        };
                        if (!capture_params.left.image &&
                            capture_params.left.external_image_view != VK_NULL_HANDLE) {
                            capture_params.left.image =
                                read_panel(VksplatViewportRenderer::OutputSlot::SplitLeft, capture_params.left.environment.enabled);
                        }
                        if (!capture_params.right.image &&
                            capture_params.right.external_image_view != VK_NULL_HANDLE) {
                            capture_params.right.image =
                                read_panel(VksplatViewportRenderer::OutputSlot::SplitRight, capture_params.right.environment.enabled);
                        }
                        if (!capture_params.left.image || !capture_params.right.image) {
                            return {};
                        }
                        capture_params.content_rect = capture_params.contentRectAt(current_size);
                        return composeSplitViewCpu(capture_params, current_size);
                    },
                    rendered_metadata,
                    current_size);
            } else {
                viewport_artifact_service_.clearViewportOutput();
            }

            // Split-view: hand both panels to gui_manager so the existing scene
            // image interop covers the left panel and a parallel slot covers the right.
            // Both arrive in the viewport pass as external Vulkan image views; the
            // CPU staging path stays as a fallback for any frame where interop fails.
            VulkanFrameResult result{};
            result.image_generation = ++split_view_image_generation_;
            if (result.image_generation == 0) {
                result.image_generation = ++split_view_image_generation_;
            }
            const bool split_uses_external_image =
                pending_split_view.enabled &&
                (pending_split_view.left.external_image_view != VK_NULL_HANDLE ||
                 pending_split_view.right.external_image_view != VK_NULL_HANDLE);
            if (split_uses_external_image) {
                result.completion_semaphore = latest_vksplat_completion_semaphore;
                result.completion_value = latest_vksplat_completion_value;
            }
            result.size = vulkan_viewport_image_size_;
            result.flip_y = vulkan_viewport_image_flip_y_;
            result.matches_viewport_extent = true;
            vulkan_viewport_coordinate_size_ = current_size;

            const auto tensor_size = [](const lfs::core::Tensor& t) -> glm::ivec2 {
                const auto layout = lfs::rendering::detectImageLayout(t);
                if (layout == lfs::rendering::ImageLayout::Unknown) {
                    return {0, 0};
                }
                return {lfs::rendering::imageWidth(t, layout),
                        lfs::rendering::imageHeight(t, layout)};
            };

            if (pending_split_view.enabled) {
                if (auto left_tensor = pending_split_view.left.image) {
                    const auto sz = tensor_size(*left_tensor);
                    result.split_left_image_generation =
                        gt_comparison_cuda_image_ && gt_comparison_cuda_image_.get() == left_tensor.get()
                            ? split_left_image_generation_
                            : result.image_generation;
                    result.image = std::move(left_tensor);
                    result.size = sz;
                    result.flip_y = pending_split_view.left.flip_y;
                }
                if (auto right_tensor = pending_split_view.right.image) {
                    const auto sz = tensor_size(*right_tensor);
                    gt_comparison_detail::updateSplitImageGeneration(
                        right_tensor.get(),
                        sz,
                        gt_async_held_display_.get(),
                        split_right_source_size_,
                        result.image_generation,
                        split_right_image_generation_);
                    split_right_source_size_ = sz;
                    result.split_right_image = std::move(right_tensor);
                    result.split_right_image_generation = split_right_image_generation_;
                    result.split_right_size = sz;
                    result.split_right_flip_y = pending_split_view.right.flip_y;
                } else {
                    gt_comparison_detail::updateSplitImageGeneration(
                        nullptr,
                        {0, 0},
                        gt_async_held_display_.get(),
                        split_right_source_size_,
                        result.image_generation,
                        split_right_image_generation_);
                    split_right_source_size_ = {0, 0};
                    result.split_right_image_generation = split_right_image_generation_;
                }
            }
            if (!pending_split_view.enabled) {
                release_inactive_split_outputs();
            }
            if (scene_manager)
                noteImportRenderFrame(scene_manager->getScene().renderGeneration(), render_error);
            commit_rendered_training_preview();
            result.rendered = true;
            return result;
        }

        if (!rendered_image) {
            const bool shared_scratch_retryable =
                synchronize_vksplat_input_upload &&
                isRetryableSharedScratchUnavailable(render_error);
            if (shared_scratch_retryable) {
                noteTrainingPreviewDeferred(frame_dirty);
                const DirtyMask retry_dirty = vksplatSharedScratchRetryDirty(frame_dirty);
                queueSharedScratchRetry(retry_dirty);
                render_lock.reset();
                const bool cached_size_matches = vulkan_viewport_image_size_ == render_size;
                if (has_cached_viewport_output && !vksplat_viewport_resize && cached_size_matches) {
                    LOG_DEBUG("{} ({}); returning cached viewport image, retry_dirty=0x{:x}",
                              "VkSplat shared scratch unavailable",
                              render_error,
                              retry_dirty);
                    defer_shared_scratch(render_error);
                    return cached_frame_result(true);
                }
                if (render_error.find("arena is busy") != std::string::npos &&
                    vksplat_viewport_renderer_) {
                    // Cold start and resize have no matching publication to
                    // return, but still need the same bounded priority on their
                    // next attempt.
                    vksplat_viewport_renderer_->requestArenaHandoff();
                }

                LOG_DEBUG("{} ({}); skipping viewport frame, retry_dirty=0x{:x}, cached_output={}, vksplat_resize={}, cached_size={}x{}, render_size={}x{}",
                          "VkSplat shared scratch unavailable",
                          render_error,
                          retry_dirty,
                          has_cached_viewport_output,
                          vksplat_viewport_resize,
                          vulkan_viewport_image_size_.x,
                          vulkan_viewport_image_size_.y,
                          render_size.x,
                          render_size.y);
                return {.deferred = true};
            }

            if (has_visible_gaussian_model &&
                lfs::rendering::isVkSplatBackend(frame_settings.raster_backend)) {
                const std::string degraded_error =
                    render_error.empty() ? "missing image payload" : render_error;
                noteImportRenderFrame(scene_manager->getScene().renderGeneration(), degraded_error);
                if (last_logged_vksplat_render_error_ != degraded_error) {
                    last_logged_vksplat_render_error_ = degraded_error;
                    LOG_ERROR("VkSplat entered degraded mode; retaining the last good viewport image: {}",
                              degraded_error);
                }

                // A failed attempt never publishes its candidate completion
                // value. Retry next frame, but keep presenting the previous
                // image when its dimensions still match.
                noteTrainingPreviewDeferred(frame_dirty);
                const DirtyMask retry_dirty = frame_dirty != 0 ? frame_dirty : DirtyFlag::SPLATS;
                dirty_mask_.fetch_or(retry_dirty, std::memory_order_relaxed);
                render_lock.reset();
                const bool cached_size_matches = vulkan_viewport_image_size_ == render_size;
                if (has_cached_viewport_output && !vksplat_viewport_resize && cached_size_matches) {
                    return cached_frame_result(true);
                }
                return {.deferred = true};
            }

            if (scene_manager)
                noteImportRenderFrame(scene_manager->getScene().renderGeneration(),
                                      render_error.empty() ? "missing image payload" : render_error);
            LOG_ERROR("Failed to render Vulkan viewport image: {}",
                      render_error.empty() ? "missing image payload" : render_error);
            retireViewportOutput();
            if (!has_point_cloud) {
                release_inactive_point_cloud();
            }
            return {};
        }

        auto viewport_image = std::move(rendered_image);
        vksplat_stale_frame_guard_.onSuccess();
        vulkan_viewport_image_ = viewport_image;
        ++vulkan_viewport_image_generation_;
        if (vulkan_viewport_image_generation_ == 0)
            ++vulkan_viewport_image_generation_;
        vulkan_external_viewport_image_ = VK_NULL_HANDLE;
        vulkan_external_viewport_image_view_ = VK_NULL_HANDLE;
        vulkan_external_viewport_image_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
        vulkan_external_viewport_image_generation_ = 0;
        vulkan_viewport_image_size_ = render_size;
        vulkan_viewport_image_alloc_size_ = render_size;
        vulkan_viewport_coordinate_size_ = current_size;
        vulkan_viewport_image_flip_y_ = !rendered_metadata.flip_y;
        viewport_artifact_service_.updateFromImageOutput(
            std::move(viewport_image), rendered_metadata, render_size, true);
        release_inactive_split_outputs();
        if (has_visible_gaussian_model && !frame_settings.point_cloud_mode) {
            release_inactive_point_cloud();
        }

        if (resize_result.completed) {
            lfs::core::Tensor::trim_memory_pool();
        }

        if (scene_manager)
            noteImportRenderFrame(scene_manager->getScene().renderGeneration(), render_error);
        queueCameraMetricsRefreshIfStale(scene_manager);
        viewport_interaction_context_.scene_manager = scene_manager;
        FrameResources split_info_resources;
        if (rendered_split_info) {
            split_info_resources.split_view_executed = true;
            split_info_resources.split_info = std::move(*rendered_split_info);
        }
        split_view_service_.updateInfo(split_info_resources);

        commit_rendered_training_preview();
        return {.image = vulkan_viewport_image_,
                .image_generation = vulkan_viewport_image_generation_,
                .size = vulkan_viewport_image_size_,
                .flip_y = vulkan_viewport_image_flip_y_,
                .matches_viewport_extent = true,
                .rendered = true};
    }

    std::expected<void, std::string> RenderingManager::ensureVksplatTrainingSharedScratchReady(
        VulkanContext& context,
        const lfs::core::SplatData& model,
        glm::ivec2 viewport_size) {
        const RenderSettings settings = getSettings();
        if (!lfs::rendering::isVkSplatBackend(settings.raster_backend) || model.size() <= 0) {
            return {};
        }
        if (viewport_size.x <= 0 || viewport_size.y <= 0) {
            viewport_size = getRenderedSize();
        }
        if (viewport_size.x <= 0 || viewport_size.y <= 0) {
            viewport_size = {1280, 720};
        }
        if (!vksplat_viewport_renderer_) {
            vksplat_viewport_renderer_ = std::make_unique<VksplatViewportRenderer>();
        }
        if (auto ok = vksplat_viewport_renderer_->ensureHandshakeReady(context); !ok) {
            return std::unexpected(ok.error());
        }
        return vksplat_viewport_renderer_->ensureTrainingSharedScratchReady(
            context,
            static_cast<std::size_t>(model.size()),
            viewport_size);
    }

    lfs::io::SplatTensorAllocator RenderingManager::makeSplatTensorAllocator() const {
        if (!last_vulkan_context_ || !last_vulkan_context_->externalMemoryInteropEnabled()) {
            return {};
        }
        return [context = last_vulkan_context_](lfs::core::TensorShape shape,
                                                const size_t capacity,
                                                const lfs::core::DataType dtype,
                                                const std::string_view name) -> lfs::core::Tensor {
            const std::string debug_name{name};
            auto tensor = makeVulkanExternalTensor(
                *context,
                std::move(shape),
                dtype,
                capacity,
                debug_name.c_str());
            if (!tensor) {
                throw lfs::core::TensorError(std::format(
                    "Vulkan-external thumbnail splat tensor allocation failed for '{}': {}",
                    debug_name,
                    tensor.error()));
            }
            tensor->set_name(debug_name);
            return std::move(*tensor);
        };
    }

    void RenderingManager::clearSelectionIsolationView() {
        std::lock_guard lock(isolation_mutex_);
        isolation_view_.reset();
        isolation_view_key_ = {};
    }

    bool RenderingManager::applySelectionIsolation(SceneManager& scene_manager, SceneRenderState& state,
                                                   const bool enabled, const SplitViewMode split_mode) {
        const auto* source = state.combined_model;
        const auto* trainer = scene_manager.getTrainerManager();
        const bool eligible = enabled && !splitViewUsesNodeComparison(split_mode) && !independent_panel_overrides_ &&
                              source && !source->lod_tree && state.has_selection && state.selection_mask &&
                              state.selection_mask->numel() == source->size() &&
                              !(scene_manager.hasDataset() && trainer && trainer->isTrainingActive());
        if (!eligible) {
            clearSelectionIsolationView();
            return false;
        }

        const auto& scene = scene_manager.getScene();
        const IsolationViewKey key{source, state.selection_mask, scene.selectionGeneration(),
                                   scene.renderGeneration(), source->deleted_mask_version(),
                                   source == temporal_sample_.get() ? temporal_sample_revision_ : 0};
        std::lock_guard lock(isolation_mutex_);
        if (!isolation_view_ || isolation_view_key_ != key) {
            auto hidden = state.selection_mask->to(core::DataType::Bool).logical_not();
            if (hidden.device() != source->means_raw().device())
                hidden = hidden.to(source->means_raw().device());
            if (source->deleted_mask_matches_size())
                hidden = hidden.logical_or(source->deleted());
            // Publish a dense mask so readers never materialize deferred tensors concurrently.
            isolation_view_ = std::make_shared<const core::SplatData>(
                source->render_with_deleted_mask(hidden.contiguous(), ++isolation_revision_));
            isolation_view_key_ = key;
        }

        state.combined_model = isolation_view_.get();
        state.owned_combined_model = isolation_view_;
        return true;
    }

    SceneRenderState RenderingManager::buildSelectionRenderState(
        SceneManager& scene_manager,
        const bool match_isolation,
        const std::optional<SplitViewPanelId> panel) {
        auto state = scene_manager.buildRenderState();
        // Script-created splats can be editable before a file import sets the scene content type.
        if (!state.combined_model)
            state.combined_model = scene_manager.getModelForRendering();
        applyTemporalPoseToSceneState(&scene_manager, state);
        if (match_isolation) {
            const auto [enabled, split_mode] = selectionIsolationSettings();
            (void)applySelectionIsolation(scene_manager, state, enabled, split_mode);
        }
        applyPanelSelectionScope(scene_manager, state, panel);
        return state;
    }

    RenderingManager::SelectionVisibilityRevision RenderingManager::selectionVisibilityRevision() const {
        const auto [isolation_enabled, split_mode] = selectionIsolationSettings();
        std::uint64_t isolation_revision = 0;
        {
            std::lock_guard lock(isolation_mutex_);
            isolation_revision = isolation_revision_;
        }
        return {
            .isolation_enabled = isolation_enabled,
            .split_view_mode = split_mode,
            .isolation_revision = isolation_revision,
            .temporal_active = temporal_splat_seconds_.has_value(),
            .temporal_seconds = temporal_splat_seconds_.value_or(0.0),
            .temporal_revision = temporal_sample_revision_,
        };
    }

    std::optional<int32_t> RenderingManager::resolveComparisonPanelNodeId(
        const core::Scene& scene, const SplitViewPanelId panel) const {
        const auto settings = getSettings();
        if (!splitViewUsesNodeComparison(settings.split_view_mode)) {
            return std::nullopt;
        }
        const auto pair = resolveNodeComparisonPair(
            scene,
            settings.split_view_offset,
            settings.split_view_left_node_id,
            settings.split_view_right_node_id);
        if (!pair) {
            return core::NULL_NODE;
        }
        const auto& slot = panel == SplitViewPanelId::Right ? pair->right : pair->left;
        return slot.node ? slot.node->id : core::NULL_NODE;
    }

    std::optional<RayPickScope> RenderingManager::resolvePanelRayPickScope(
        const core::Scene& scene, const SplitViewPanelId panel) const {
        const auto settings = getSettings();
        if (splitViewUsesNodeComparison(settings.split_view_mode)) {
            RayPickScope scope{.restrict_nodes = true};
            const auto pair = resolveNodeComparisonPair(
                scene,
                settings.split_view_offset,
                settings.split_view_left_node_id,
                settings.split_view_right_node_id);
            if (pair) {
                const auto& slot = panel == SplitViewPanelId::Right ? pair->right : pair->left;
                if (slot.node) {
                    scope.allowed_nodes.push_back(slot.node->id);
                }
            }
            return scope;
        }

        if (splitViewUsesIndependentPanels(settings.split_view_mode) && independent_panel_overrides_) {
            const auto& overrides = independent_panel_overrides_->panels[splitViewPanelIndex(panel)];
            RayPickScope scope{.restrict_nodes = true};
            for (const auto* node : scene.getNodes()) {
                if (!node) {
                    continue;
                }
                if (std::find(overrides.visible_nodes.begin(),
                              overrides.visible_nodes.end(),
                              node->uuid) != overrides.visible_nodes.end()) {
                    scope.allowed_nodes.push_back(node->id);
                }
                for (const auto& [uuid, delta] : overrides.transforms) {
                    if (node->uuid == uuid) {
                        scope.transform_overrides.emplace_back(node->id, delta);
                    }
                }
            }
            return scope;
        }

        return std::nullopt;
    }

    std::optional<std::vector<bool>> RenderingManager::panelSelectionNodeMask(
        const SceneManager& scene_manager,
        const std::optional<SplitViewPanelId> panel) const {
        if (!panel) {
            return std::nullopt;
        }
        const auto settings = getSettings();
        const auto& scene = scene_manager.getScene();
        const auto combined_slots = scene.getCombinedSplatNodeSlots();
        const auto visible_slots = scene.getVisibleSplatNodeSlots();
        std::size_t slot_count = std::max<std::size_t>(combined_slots.size(), 1u);
        for (const auto& slot : combined_slots) {
            slot_count = std::max(slot_count, slot.slot_index + 1u);
        }
        for (const auto& slot : visible_slots) {
            slot_count = std::max(slot_count, slot.slot_index + 1u);
        }

        if (splitViewUsesNodeComparison(settings.split_view_mode)) {
            std::vector<bool> mask(slot_count, false);
            const auto pair = resolveNodeComparisonPair(
                scene,
                settings.split_view_offset,
                settings.split_view_left_node_id,
                settings.split_view_right_node_id);
            if (!pair) {
                return mask;
            }
            const auto& entry = *panel == SplitViewPanelId::Right ? pair->right : pair->left;
            if (entry.node && entry.node->type == core::NodeType::SPLAT &&
                scene.isNodeEffectivelyVisible(entry.node->id) &&
                entry.splat_slot) {
                if (*entry.splat_slot >= mask.size()) {
                    mask.resize(*entry.splat_slot + 1u, false);
                }
                mask[*entry.splat_slot] = true;
            }
            return mask;
        }

        if (splitViewUsesIndependentPanels(settings.split_view_mode) && independent_panel_overrides_) {
            const auto& overrides = independent_panel_overrides_->panels[splitViewPanelIndex(*panel)];
            std::vector<bool> mask(slot_count, false);
            for (const auto& slot : visible_slots) {
                if (!slot.node || slot.slot_index >= mask.size()) {
                    continue;
                }
                mask[slot.slot_index] = std::find(overrides.visible_nodes.begin(),
                                                  overrides.visible_nodes.end(),
                                                  slot.node->uuid) != overrides.visible_nodes.end();
            }
            return mask;
        }

        return std::nullopt;
    }

    void RenderingManager::applyPanelSelectionScope(
        const SceneManager& scene_manager,
        SceneRenderState& scene_state,
        const std::optional<SplitViewPanelId> panel) const {
        if (!panel) {
            return;
        }
        const auto settings = getSettings();
        const auto panel_mask = panelSelectionNodeMask(scene_manager, panel);
        if (!panel_mask) {
            return;
        }

        const std::size_t target_size = std::max({scene_state.model_transforms.size(),
                                                  scene_state.node_visibility_mask.size(),
                                                  panel_mask->size()});
        if (scene_state.node_visibility_mask.empty()) {
            scene_state.node_visibility_mask.assign(target_size, true);
        } else if (scene_state.node_visibility_mask.size() < target_size) {
            scene_state.node_visibility_mask.resize(target_size, false);
        }
        for (std::size_t i = 0; i < target_size; ++i) {
            const bool panel_allows = i < panel_mask->size() && (*panel_mask)[i];
            scene_state.node_visibility_mask[i] = scene_state.node_visibility_mask[i] && panel_allows;
        }

        if (splitViewUsesIndependentPanels(settings.split_view_mode) && independent_panel_overrides_) {
            const auto& overrides = independent_panel_overrides_->panels[splitViewPanelIndex(*panel)];
            const auto& scene = scene_manager.getScene();
            for (const auto& slot : scene.getVisibleSplatNodeSlots()) {
                if (!slot.node || slot.slot_index >= scene_state.model_transforms.size()) {
                    continue;
                }
                for (const auto& [uuid, transform] : overrides.transforms) {
                    if (slot.node->uuid == uuid) {
                        scene_state.model_transforms[slot.slot_index] =
                            transform * scene_state.model_transforms[slot.slot_index];
                    }
                }
            }
        }
    }

    bool RenderingManager::validateSelectionTransformMapping(const SceneRenderState& scene_state) {
        const auto* const model = scene_state.combined_model;
        if (!model || model->size() == 0) {
            return true;
        }
        const bool has_indices = scene_state.transform_indices &&
                                 scene_state.transform_indices->is_valid() &&
                                 scene_state.transform_indices->numel() == model->size();
        if (has_indices) {
            return true;
        }
        const lfs::rendering::GaussianSceneState scene{
            .model_transforms = &scene_state.model_transforms,
            .transform_indices = scene_state.transform_indices,
            .node_visibility_mask = scene_state.node_visibility_mask,
        };
        return !VksplatViewportRenderer::requiresTransformIndices(scene);
    }

    std::pair<bool, SplitViewMode> RenderingManager::selectionIsolationSettings() const {
        std::lock_guard lock(settings_mutex_);
        return {settings_.isolate_selected_gaussians, settings_.split_view_mode};
    }

    bool RenderingManager::selectionIsolationEnabled() const {
        return selectionIsolationSettings().first;
    }

    core::Tensor RenderingManager::selectionVisibility(SceneManager& scene_manager, const bool match_isolation) {
        const auto [enabled, split_mode] = selectionIsolationSettings();
        const bool isolation_requested = match_isolation && enabled;
        if (!temporal_splat_seconds_ && !isolation_requested)
            return {};
        auto render_lock = acquireLiveModelRenderLock(&scene_manager);
        auto state = buildSelectionRenderState(scene_manager);
        if (!state.combined_model)
            return {};
        const bool temporal = state.combined_model == temporal_sample_.get();
        const bool isolated = isolation_requested &&
                              applySelectionIsolation(scene_manager, state, true, split_mode);
        const auto* model = state.combined_model;
        core::Tensor visible;
        if (temporal) {
            const auto& logits = model->opacity_raw();
            logits.sync_to_stream(core::getCurrentCUDAStream());
            visible = logits.flatten().gt(core::temporal_hidden_logit);
        }
        if (isolated) {
            auto live = model->deleted().logical_not();
            if (visible.is_valid())
                live.and_live_(visible);
            return live;
        }
        return visible;
    }

    void RenderingManager::applyTemporalPoseToSceneState(SceneManager* scene_manager, SceneRenderState& scene_state) {
        const auto* model = scene_state.combined_model;
        if (!scene_manager || !model || !temporal_splat_seconds_)
            return;
        const auto& scene = scene_manager->getScene();
        const auto slots = scene.getCombinedSplatNodeSlots(model);
        std::vector<TemporalMotionSlotKey> current_slots;
        current_slots.reserve(slots.size());
        for (const auto& slot : slots) {
            const auto* source = slot.node ? slot.node->model.get() : nullptr;
            current_slots.push_back(TemporalMotionSlotKey{
                .uuid = slot.node ? slot.node->uuid : core::Uuid{},
                .model = source,
                .count = source ? source->size() : 0,
                .rows = source ? static_cast<const void*>(source->temporal_rows.get()) : nullptr,
                .timeline = source ? static_cast<const void*>(source->playback_timeline.get()) : nullptr,
            });
        }
        if (temporal_sample_live_revision_ || temporal_source_ != model || temporal_motion_slots_ != current_slots) {
            temporal_sample_live_revision_.reset();
            temporal_motion_gpu_ = uploadTemporalMotion(scene, *model, temporal_motion_ranges_);
            temporal_source_ = model;
            temporal_motion_slots_ = std::move(current_slots);
            temporal_sample_.reset();
            temporal_sample_seconds_.reset();
        }
        if (temporal_motion_gpu_.is_valid()) {
            const auto generation = scene.renderGeneration();
            if (!temporal_sample_ || temporal_sample_seconds_ != temporal_splat_seconds_ || temporal_source_generation_ != generation ||
                temporal_sample_->deleted_mask_version() != model->deleted_mask_version()) {
                std::vector<lfs::training::TemporalRasterRange> ranges;
                if (!temporal_motion_ranges_.empty()) {
                    ranges.reserve(temporal_motion_ranges_.size());
                    for (const auto& [uuid, count, timeline] : temporal_motion_ranges_) {
                        const auto preview = temporal_preview_times_.find(uuid);
                        const double seconds = preview == temporal_preview_times_.end()
                                                   ? *temporal_splat_seconds_
                                                   : preview->second;
                        lfs::training::append_playback_ranges(ranges, count, timeline.get(), seconds);
                    }
                }
                const cudaStream_t stream =
                    vksplat_viewport_renderer_ ? vksplat_viewport_renderer_->renderStream() : nullptr;
                auto pose = lfs::training::deform_temporal_tensors(
                    model->means_raw(), model->rotation_raw(), model->opacity_raw(),
                    {.motion = temporal_motion_gpu_, .gradient = {}, .seconds = *temporal_splat_seconds_, .batch_pose = nullptr},
                    stream, makeViewerSplatTensorAllocator(), ranges);
                temporal_sample_ = std::make_shared<const core::SplatData>(
                    model->render_pose(std::move(pose.means), std::move(pose.rotations), std::move(pose.logits)));
                ++temporal_sample_revision_;
                temporal_sample_seconds_ = temporal_splat_seconds_;
                temporal_source_generation_ = generation;
            }
            scene_state.combined_model = temporal_sample_.get();
            scene_state.owned_combined_model = temporal_sample_;
        }
    }

} // namespace lfs::vis
