/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "viewport_artifact_service.hpp"
#include "core/cuda_error.hpp"
#include "rendering/rendering.hpp"
#include <cmath>
#include <cuda_runtime.h>

namespace lfs::vis {

    namespace {

        // Converts a stored depth value to a view-depth sample. Linear depth keeps its
        // sign for an orthographic frame, whose eye setback draws geometry at and behind
        // the eye plane; 1e9 and above marks an empty pixel.
        [[nodiscard]] lfs::rendering::DepthSample linearizeDepthSample(const float depth_sample,
                                                                       const float near_plane,
                                                                       const float far_plane,
                                                                       const bool orthographic,
                                                                       const bool depth_is_ndc) {
            using lfs::rendering::DepthSample;
            if (!depth_is_ndc) {
                return DepthSample::fromViewDepth(depth_sample, orthographic);
            }

            constexpr float DEPTH_BG_THRESHOLD = 0.9999f;
            if (!std::isfinite(depth_sample) || depth_sample >= DEPTH_BG_THRESHOLD) {
                return DepthSample::background();
            }

            if (orthographic) {
                return DepthSample::fromViewDepth(near_plane + depth_sample * (far_plane - near_plane), true);
            }

            const float z_ndc = depth_sample * 2.0f - 1.0f;
            const float A = (far_plane + near_plane) / (far_plane - near_plane);
            const float B = (2.0f * far_plane * near_plane) / (far_plane - near_plane);
            return DepthSample::fromViewDepth(B / (A - z_ndc), false);
        }

    } // namespace

    ViewportArtifactService::~ViewportArtifactService() = default;

    bool ViewportArtifactService::hasGpuFrame() const {
        return gpu_frame_ && gpu_frame_->valid();
    }

    std::shared_ptr<lfs::core::Tensor> ViewportArtifactService::getCapturedImageIfCurrent() const {
        if (captured_image_ && captured_artifact_generation_ == artifact_generation_) {
            return captured_image_;
        }
        return {};
    }

    void ViewportArtifactService::invalidateCapture() {
        captured_image_.reset();
        lazy_captured_image_.reset();
        captured_artifact_generation_ = 0;
        lazy_captured_artifact_generation_ = 0;
        ++artifact_generation_;
        if (artifact_generation_ == 0) {
            artifact_generation_ = 1;
        }
    }

    void ViewportArtifactService::clearViewportOutput() {
        depth_sampler_ = {};
        metadata_ = {};
        gpu_frame_.reset();
        rendered_size_ = {0, 0};
        lazy_capture_ = {};
        invalidateCapture();
    }

    void ViewportArtifactService::invalidateCapturedImage() {
        invalidateCapture();
    }

    void ViewportArtifactService::updateFromFrameResources(const FrameResources& resources,
                                                           const bool viewport_output_updated) {
        depth_sampler_ = {};
        metadata_ = resources.cached_metadata;
        gpu_frame_ = resources.cached_gpu_frame;
        rendered_size_ = resources.cached_result_size;
        if (viewport_output_updated) {
            invalidateCapture();
        }
    }

    void ViewportArtifactService::updateFromImageOutput(std::shared_ptr<lfs::core::Tensor> image,
                                                        const lfs::rendering::FrameMetadata& metadata,
                                                        const glm::ivec2& rendered_size,
                                                        const bool viewport_output_updated) {
        depth_sampler_ = {};
        metadata_ = makeCachedRenderMetadata(metadata);
        gpu_frame_.reset();
        rendered_size_ = rendered_size;
        lazy_capture_ = {};
        lazy_captured_image_.reset();
        lazy_captured_artifact_generation_ = 0;
        if (viewport_output_updated) {
            invalidateCapture();
        }
        storeCapturedImage(std::move(image));
    }

    void ViewportArtifactService::storeCapturedImage(std::shared_ptr<lfs::core::Tensor> image) {
        captured_image_ = std::move(image);
        captured_artifact_generation_ = captured_image_ ? artifact_generation_ : 0;
    }

    void ViewportArtifactService::setLazyCapture(LazyCaptureFn fn,
                                                 const lfs::rendering::FrameMetadata& metadata,
                                                 const glm::ivec2& rendered_size) {
        depth_sampler_ = {};
        metadata_ = makeCachedRenderMetadata(metadata);
        gpu_frame_.reset();
        rendered_size_ = rendered_size;
        invalidateCapture();
        lazy_capture_ = std::move(fn);
    }

    void ViewportArtifactService::setLazyCaptureForCurrentOutput(
        LazyCaptureFn fn,
        const lfs::rendering::FrameMetadata& metadata,
        const glm::ivec2& rendered_size) {
        depth_sampler_ = {};
        metadata_ = makeCachedRenderMetadata(metadata);
        gpu_frame_.reset();
        rendered_size_ = rendered_size;
        lazy_captured_image_.reset();
        lazy_captured_artifact_generation_ = 0;
        lazy_capture_ = std::move(fn);
    }

    std::shared_ptr<lfs::core::Tensor> ViewportArtifactService::resolveLazyCapture() {
        if (!lazy_capture_) {
            return {};
        }
        if (lazy_captured_image_ && lazy_captured_artifact_generation_ == artifact_generation_) {
            return lazy_captured_image_;
        }
        auto image = lazy_capture_();
        lazy_captured_image_ = image;
        lazy_captured_artifact_generation_ = lazy_captured_image_ ? artifact_generation_ : 0;
        return image;
    }

    lfs::rendering::DepthSample ViewportArtifactService::sampleLinearDepth(
        const int x,
        const int y,
        const glm::ivec2& fallback_viewport_size,
        const std::optional<SplitViewPanelId> panel, const bool nonblocking) const {
        using lfs::rendering::DepthSample;
        // Dedicated samplers (point clouds) report positive depth through the float contract.
        if (depth_sampler_)
            return DepthSample::fromLegacy(depth_sampler_(x, y, panel, nonblocking));

        int viewport_width = rendered_size_.x;
        int viewport_height = rendered_size_.y;
        if (viewport_width <= 0 || viewport_height <= 0) {
            viewport_width = fallback_viewport_size.x;
            viewport_height = fallback_viewport_size.y;
            if (viewport_width <= 0 || viewport_height <= 0) {
                return DepthSample::unavailable();
            }
        }

        DepthSample splat_depth = DepthSample::unavailable();

        const float active_near_plane =
            (gpu_frame_ && gpu_frame_->valid()) ? gpu_frame_->near_plane
                                                : (metadata_.valid ? metadata_.near_plane
                                                                   : lfs::rendering::DEFAULT_NEAR_PLANE);
        const float active_far_plane =
            (gpu_frame_ && gpu_frame_->valid()) ? gpu_frame_->far_plane
                                                : (metadata_.valid ? metadata_.far_plane
                                                                   : lfs::rendering::DEFAULT_FAR_PLANE);
        const bool active_orthographic =
            (gpu_frame_ && gpu_frame_->valid()) ? gpu_frame_->orthographic
                                                : metadata_.orthographic;

        if (metadata_.valid) {
            const lfs::core::Tensor* depth_ptr = nullptr;
            int panel_local_x = x;
            int panel_viewport_width = viewport_width;

            if (metadata_.depth_panel_count > 0) {
                size_t panel_index = 0;
                int panel_start_x = 0;
                int panel_end_x = viewport_width;

                if (panel && metadata_.depth_panel_count > 1) {
                    panel_index = (*panel == SplitViewPanelId::Right) ? 1 : 0;
                } else if (!panel && metadata_.depth_panel_count > 1) {
                    for (size_t i = 0; i < metadata_.depth_panel_count && i < metadata_.depth_panels.size(); ++i) {
                        const auto& depth_panel = metadata_.depth_panels[i];
                        const int candidate_start =
                            static_cast<int>(std::lround(static_cast<float>(viewport_width) * depth_panel.start_position));
                        const int candidate_end =
                            static_cast<int>(std::lround(static_cast<float>(viewport_width) * depth_panel.end_position));
                        if (x >= candidate_start && (x < candidate_end || i + 1 == metadata_.depth_panel_count)) {
                            panel_index = i;
                            panel_start_x = candidate_start;
                            panel_end_x = candidate_end;
                            break;
                        }
                    }
                }

                if (panel_index < metadata_.depth_panel_count && panel_index < metadata_.depth_panels.size()) {
                    const auto& depth_panel = metadata_.depth_panels[panel_index];
                    panel_start_x =
                        static_cast<int>(std::lround(static_cast<float>(viewport_width) * depth_panel.start_position));
                    panel_end_x =
                        static_cast<int>(std::lround(static_cast<float>(viewport_width) * depth_panel.end_position));
                    panel_viewport_width = std::max(panel_end_x - panel_start_x, 1);
                    if (!panel) {
                        panel_local_x -= panel_start_x;
                    }
                    if (depth_panel.depth && depth_panel.depth->is_valid()) {
                        depth_ptr = depth_panel.depth.get();
                    }
                }
            }

            if (depth_ptr && depth_ptr->ndim() == 3) {
                const int depth_height = static_cast<int>(depth_ptr->size(1));
                const int depth_width = static_cast<int>(depth_ptr->size(2));

                int scaled_x = x;
                int scaled_y = y;
                if (depth_width != panel_viewport_width || depth_height != viewport_height) {
                    scaled_x = static_cast<int>(static_cast<float>(panel_local_x) * depth_width / panel_viewport_width);
                    scaled_y = static_cast<int>(static_cast<float>(y) * depth_height / viewport_height);
                } else {
                    scaled_x = panel_local_x;
                }

                if (scaled_x >= 0 && scaled_x < depth_width && scaled_y >= 0 && scaled_y < depth_height) {
                    float d;
                    const float* gpu_ptr = depth_ptr->ptr<float>() + scaled_y * depth_width + scaled_x;
                    const cudaStream_t stream = depth_ptr->stream();
                    LFS_CUDA_CHECK(cudaMemcpyAsync(&d,
                                                   gpu_ptr,
                                                   sizeof(float),
                                                   cudaMemcpyDeviceToHost,
                                                   stream));
                    LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                    splat_depth = linearizeDepthSample(
                        d, active_near_plane, active_far_plane, active_orthographic, metadata_.depth_is_ndc);
                }
            }
        }

        return splat_depth;
    }

} // namespace lfs::vis
