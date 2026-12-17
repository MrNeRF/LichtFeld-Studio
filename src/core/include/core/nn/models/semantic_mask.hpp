/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/nn/models/llmdet.hpp"
#include "core/nn/models/sam2.hpp"
#include "core/tensor.hpp"
#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <functional>
#include <optional>
#include <vector>

namespace lfs::core::nn::models {

    struct SemanticMaskOptions {
        float confidence = 0.4f;
        size_t max_instances = 256;
        float nms_iou = 0.7f;
        bool refine_boxes = true;
    };

    struct SemanticDetections {
        std::vector<std::array<float, 4>> boxes;
        bool limited = false;
    };

    struct SemanticRawDetection {
        std::array<float, 4> box;
        float score = 0.f;
    };

    struct SemanticRawDetections {
        int width = 0;
        int height = 0;
        // Finite, clamped pixel-space proposals sorted descending by score.
        std::vector<SemanticRawDetection> candidates;
    };

    struct SemanticMaskPrediction {
        // [1, H, W] fp32 binary 0/1 mask on caller's CUDA stream; empty when matched_objects == 0.
        Tensor mask;
        // [1, 256, 256] fp32 clamped [-32, 32] union logits; empty when matched_objects == 0.
        Tensor low_res_logits;
        float quality = 0.f;
        int matched_objects = 0;
        bool limited = false;
    };

    // Run LLMDet once on a CUDA RGB [0, 1] NCHW [1, 3, H, W] tensor and collect
    // all finite, non-degenerate pixel-space proposals sorted descending by score
    // before confidence thresholding and NMS.
    [[nodiscard]] LFS_CORE_API lfs::Result<SemanticRawDetections> detect_semantic_raw(
        const LlmDet& detector,
        const Tensor& rgb_nchw,
        const LlmDetText& text,
        int width,
        int height,
        cudaStream_t stream);

    // Filter raw proposals from detect_semantic_raw using confidence thresholding,
    // greedy IoU NMS, and max_instances cap.
    [[nodiscard]] LFS_CORE_API lfs::Result<SemanticDetections> filter_semantic_detections(
        const SemanticRawDetections& raw,
        const SemanticMaskOptions& options = {});

    // Run LLMDet on a CUDA RGB [0, 1] NCHW [1, 3, H, W] tensor and filter proposals
    // with confidence thresholding, stable score ordering, and greedy IoU NMS.
    [[nodiscard]] LFS_CORE_API lfs::Result<SemanticDetections> detect_semantic_boxes(
        const LlmDet& detector,
        const Tensor& rgb_nchw,
        const LlmDetText& text,
        int width,
        int height,
        cudaStream_t stream,
        const SemanticMaskOptions& options = {});

    // Segment detected pixel-space boxes with an image-encoded SAM2 model and union
    // them into a single binary mask. Returns an empty prediction immediately when
    // detected.boxes is empty, or std::nullopt when cancelled.
    [[nodiscard]] LFS_CORE_API lfs::Result<std::optional<SemanticMaskPrediction>> segment_semantic_boxes(
        Sam2& model,
        const SemanticDetections& detected,
        int width,
        int height,
        cudaStream_t stream,
        const std::function<bool()>& cancelled = {},
        const std::function<void(float)>& progress = {},
        bool refine_boxes = true);

    // End-to-end headless semantic frame segmentation. Runs detection first and skips
    // Sam2::set_image when no boxes match. Invokes on_sam_encoded right after a fresh
    // Sam2::set_image call succeeds. Returns std::nullopt when cancelled.
    [[nodiscard]] LFS_CORE_API lfs::Result<std::optional<SemanticMaskPrediction>> segment_semantic_frame(
        const LlmDet& detector,
        Sam2& model,
        const Tensor& rgb_nchw,
        const LlmDetText& text,
        cudaStream_t stream,
        const SemanticMaskOptions& options = {},
        const std::function<bool()>& cancelled = {},
        const std::function<void(float)>& progress = {},
        bool encode_sam_image = true,
        const std::function<void()>& on_sam_encoded = {});

} // namespace lfs::core::nn::models
