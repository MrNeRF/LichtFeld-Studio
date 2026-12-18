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

    bool ViewportArtifactService::panelHasExactCachedDepth(
        const std::optional<SplitViewPanelId> panel) const {
        if (!metadata_.valid || metadata_.depth_panel_count == 0) {
            return false;
        }
        if (metadata_.depth_panel_count > 1 && !panel) {
            return false;
        }
        const size_t panel_index = panel && *panel == SplitViewPanelId::Right ? 1u : 0u;
        if (panel_index >= metadata_.depth_panel_count ||
            panel_index >= metadata_.depth_panels.size()) {
            return false;
        }
        const auto& depth_panel = metadata_.depth_panels[panel_index];
        return depth_panel.exact_depth && depth_panel.depth && depth_panel.depth->is_valid();
    }

    lfs::rendering::DepthSample ViewportArtifactService::sampleLinearDepth(
        const glm::ivec2 pixel,
        const glm::ivec2 source_size,
        const std::optional<SplitViewPanelId> panel, const bool nonblocking) const {
        using lfs::rendering::DepthSample;
        if (source_size.x <= 0 || source_size.y <= 0 ||
            pixel.x < 0 || pixel.y < 0 ||
            pixel.x >= source_size.x || pixel.y >= source_size.y) {
            return DepthSample::unavailable();
        }

        if (depth_sampler_)
            return depth_sampler_(pixel, source_size, panel, nonblocking);

        DepthSample splat_depth = DepthSample::unavailable();

        if (metadata_.valid) {
            if (metadata_.depth_panel_count > 1 && !panel)
                return DepthSample::unavailable();
            const size_t panel_index = panel && *panel == SplitViewPanelId::Right ? 1u : 0u;
            if (panel_index < metadata_.depth_panel_count &&
                panel_index < metadata_.depth_panels.size()) {
                const auto& depth_panel = metadata_.depth_panels[panel_index];
                const auto* const depth_ptr = depth_panel.depth.get();
                if (!depth_ptr || !depth_ptr->is_valid() || depth_ptr->ndim() != 3)
                    return splat_depth;
                const int depth_width = static_cast<int>(depth_ptr->size(2));
                const auto artifact_pixel = lfs::rendering::mapPixelCenterToArtifact(
                    pixel, source_size, depth_panel.pixel_geometry);
                if (artifact_pixel) {
                    float d;
                    const float* gpu_ptr = depth_ptr->ptr<float>() +
                                           artifact_pixel->y * depth_width + artifact_pixel->x;
                    const cudaStream_t stream = depth_ptr->stream();
                    LFS_CUDA_CHECK(cudaMemcpyAsync(&d,
                                                   gpu_ptr,
                                                   sizeof(float),
                                                   cudaMemcpyDeviceToHost,
                                                   stream));
                    LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
                    splat_depth = linearizeDepthSample(
                        d,
                        depth_panel.near_plane,
                        depth_panel.far_plane,
                        depth_panel.orthographic,
                        depth_panel.depth_is_ndc);
                }
            }
        }

        return splat_depth;
    }

} // namespace lfs::vis
